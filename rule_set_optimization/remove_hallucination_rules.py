"""Model Checking: match R against S, remove conflicts and contradictions, then verify."""
from collections import defaultdict, OrderedDict
from contextlib import closing, contextmanager, ExitStack
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from sys import getsizeof
from time import perf_counter
import sqlite3
import json
import zlib

from knowledge_base.Services_read import canonical_chunks, digest, key
from knowledge_base.Services_store import PackedAudit
from learning_stage.parallelism import automatic_workers
from .generate_VRS import generate_s, sentence_inputs
from .loss_calculation import calculate_loss, terminal_states
from .rso_settings import MODEL_CHECKING_MATCHING_BATCH_SIZE


def make_pack(candidates, schema, ids, parser_id, *, task=None):
    """Select existing complete R, without generating or converting an antecedent."""
    from knowledge_base.Services_store import seal_sf_services
    from knowledge_base.Services_read import PIPELINE_PROTOCOL
    from reasoning_stage.service_request_matching import COVER_ARBITRATION
    rules = candidates['rules']
    chosen = {rid: rules[rid] for rid in sorted(ids)}
    table = candidates['distribution']
    return dict(schema=schema, recognition=candidates['recognition'], rules=chosen,
        matching_protocol=PIPELINE_PROTOCOL, output_arbitration=COVER_ARBITRATION,
        syntax_parser_identity=parser_id, boundary_task=task,
        services=seal_sf_services(chosen, schema, provenance=candidates['provenance'],
                                 dd_distribution=table))


def write_cover_index(path, rules, *, verification=False):
    from reasoning_stage.Dependency_Conversion import _check_query_shape

    names = tuple(sorted(rules))
    symbols = {}

    def symbol(value):
        return symbols.setdefault(value, len(symbols) + 1)

    def postings():
        for ordinal, name in enumerate(names):
            rule = rules[name]
            phase = int(name.partition(':')[0][1:])
            for view in rule['antecedents']:
                deps = view['deps']
                _check_query_shape(deps)
                path_id = symbol(deps[0]) if deps else 0
                centre = symbol(key(view['base']))
                yield phase, centre, path_id, ordinal, symbol(rule['target'])

    with closing(sqlite3.connect(path)) as db, db:
        db.executescript('''
            PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-4096;
            CREATE TABLE hit(p INTEGER,b INTEGER,x INTEGER,r INTEGER,l INTEGER,
                PRIMARY KEY(p,b,x,r,l)) WITHOUT ROWID;
            CREATE TABLE symbol(id INTEGER PRIMARY KEY, value TEXT NOT NULL UNIQUE);
        ''')
        db.executemany('INSERT OR IGNORE INTO hit VALUES(?,?,?,?,?)', postings())
        db.executemany('INSERT INTO symbol(value,id) VALUES(?,?)', symbols.items())
        db.execute('CREATE TABLE centre AS SELECT p,b,MAX(x) AS edge FROM hit GROUP BY p,b')
        if verification:
            fields = ('target', 'target_kind', 'condition_count', 'source_pattern', 'antecedents')
            db.execute('CREATE TABLE rule(r INTEGER PRIMARY KEY, name TEXT, body TEXT)')
            db.executemany('INSERT INTO rule VALUES(?,?,?)', (
                (n, name, key({k: rules[name][k] for k in fields}))
                for n, name in enumerate(names)))
    return names


class CoverIndex:
    """Selections carry rule and label IDs; provenance remains with the source rules."""
    def __init__(self, db, phase):
        p, self.kind = phase['index'], phase['kinds'][0]
        self.by_base = {(self.kind, name): (b, edge) for name, b, edge in db.execute(
            'SELECT value,b,edge FROM centre JOIN symbol ON id=b WHERE p=?', (p,))}

        @lru_cache(8192)
        def number(word):
            row = db.execute('SELECT id FROM symbol WHERE value=?', (word,)).fetchone()
            return row[0] if row else -1

        self.number = number
        self.word = lru_cache(4096)(lambda i: db.execute(
            'SELECT value FROM symbol WHERE id=?', (i,)).fetchone()[0])
        self.paths = lru_cache(256)(lambda b: frozenset(x for x, in db.execute(
            'SELECT DISTINCT x FROM hit WHERE p=? AND b=?', (p,b))))
        self.providers = lru_cache(2048)(lambda q: tuple(db.execute(
            'SELECT r,l FROM hit WHERE p=? AND b=? AND x=?', (p,*q))))

    def needs_edges(self, base):
        return self.by_base[base][1] != 0

    def patterns(self, base, available):
        b = self.by_base[base][0]
        paths = self.paths(b)
        if 0 in paths:
            yield (b, 0), ()
        for path in available:
            path_id = self.number(path)
            if path_id in paths:
                yield (b, path_id), (path,)

    def hits(self, graph):
        """Resolve each S entry to every rule and target it activates."""
        for query, span in generate_s(graph, self):
            for rule, label in self.providers(query):
                yield (*span, self.word(label), rule)

    def candidate_ids(self, graph):
        """An upper bound from this graph, independent of the first MC pass."""
        ids = set()
        for tree in graph.graphs:
            for base, centres in tree.by_feature.items():
                if base not in self.by_base:
                    continue
                paths = set()
                if self.needs_edges(base):
                    for centre in centres:
                        slot = tree.alternatives[centre]['slot']
                        paths.update(e['projected'] for e in tree.edges(slot))
                for query, _ in self.patterns(base, paths):
                    ids.update(r for r, _ in self.providers(query))
        return ids


class JointReferences:
    def __init__(self, observations, rows):
        from learning_stage.concept_identification import mc_expected

        self.gold = {row['dataset_index']: {(a['start'], a['end'], a['entity']) for a in row['entities']}
                     for row in rows}
        self.sources = defaultdict(set)
        for ob in observations:
            if ob['target_kind'] != 'regular':
                raise ValueError('Complex/Atomic MC attribution is retired')
            index, span, source = ob['dataset_index'], tuple(ob['char_span']), ob['observation_id']
            for label in mc_expected(ob):
                identity = (*span, label)
                if identity not in self.gold[index]:
                    raise ValueError('Terminal source disagrees with original annotation')
                self.sources[index, identity].add(source)

    def for_sentence(self, index):
        from types import SimpleNamespace
        gold = self.gold[index]
        return SimpleNamespace(gold={index: gold},
            sources={(index, item): self.sources[index, item] for item in gold})


def check_sentence(refs, index, answer, rules):
    """Record actual winning hits and compare their outputs with this sentence's labels."""
    expected = defaultdict(set)
    for start, end, label in refs.gold[index]:
        expected[start, end].add(label)
    outputs, matches = defaultdict(set), defaultdict(list)
    views, hits, errors, repairs = {}, {}, {}, {}
    for output in answer['predictions']:
        span, labels = tuple(output['span']), set(output['labels'])
        outputs[span].update(labels)
        for raw in output['active_matches']:
            rid = raw['rule_id']
            rule = rules[rid]
            label = rule['target']
            if label not in labels:
                continue
            if rule['target_kind'] != 'regular':
                raise ValueError('Complex/Atomic MC attribution is retired')
            # Share equal requests and hits within this sentence, keeping every actual tree witness.
            request = views.setdefault(key(raw['concept_request']), raw['concept_request'])
            token = rid, label, id(request), raw['tree_id'], rule['condition_count']
            if token not in hits:
                hits[token] = dict(rule_id=rid, labels=[label], view=request, tree_ids=[raw['tree_id']],
                    condition_count=rule['condition_count'], support_rule_ids=[rid])
            details = hits[token]
            matches[span].append(details)
            if label not in expected[span]:
                errors[rid, span, label, id(details)] = dict(provider=rid, cause='regular',
                    category='conflict' if expected[span] else 'contradiction', dataset_index=index,
                    target_kind='regular', span=list(span), expected=sorted(expected[span]),
                    wrong_targets=[label], request=request, trees=details['tree_ids'],
                    matching_details=details)
            row = repairs.setdefault(('regular', span), dict(dataset_index=index, target_kind='regular',
                span=list(span), expected=sorted(expected[span]), predicted=set(), matches=[],
                source_ids=[], omitted_sources=[]))
            row['predicted'].add(label)
            row['matches'].append(details)
    rows, causes, counts = terminal_states(refs, index, expected, outputs, matches)
    return dict(states=rows, attributed_errors=list(errors.values()),
        repair_states=[dict(row, predicted=sorted(row['predicted'])) for _, row in sorted(repairs.items())],
        omission_causes=causes, **counts)


class Engine:
    """Worker for collecting all training hits or verifying retained rules."""

    def __init__(self, mode, pack, ct_cache=None):
        from nlp_module.constituency_tree import blind_ptb_session
        from reasoning_stage import service_request_matching as match

        if mode not in ('root', 'verify'):
            raise ValueError('Complex-parent Atomic matching is retired')
        self.mode, self.pack = mode, pack
        self.stack = ExitStack()
        self.stack.enter_context(blind_ptb_session(ct_cache))
        self.stack.enter_context(static_matching_cache(trusted=True, fresh=True))
        if mode == 'verify' and 'cover_index' not in pack:
            self.infer = self.stack.enter_context(match.complete_matching_session(pack))
            self.rules = pack['rules']
            return

        self.roots = []
        phases = match.matching_channels()
        if 'cover_index' not in pack:
            channels = {rule['recognition_channel'] for rule in pack['rules'].values()}
            for phase in phases:
                if phase['channel'] not in channels:
                    continue
                resources = match.channel_resources(pack, phase)
                self.roots.append((phase, resources, match._RootQueryIndex(resources)))
            return

        url = Path(pack['cover_index']).resolve().as_uri() + '?mode=ro&immutable=1'
        db = self.stack.enter_context(closing(sqlite3.connect(url, uri=True)))
        db.execute('PRAGMA cache_size=-2048')
        if mode == 'root':
            for phase in phases:
                index = CoverIndex(db, phase)
                if index.by_base:
                    resources = match.channel_graph_inputs(pack, phase['channel'])
                    self.roots.append((phase, resources, index))
            return

        # Parallel verification loads only the rules relevant to this sentence.
        packs = [match.channel_graph_inputs(pack, phase['channel']) for phase in phases]
        indexes = {phase['index']: CoverIndex(db, phase) for phase in phases}
        self.rules = {}

        @lru_cache(512)
        def read_rule(n):
            name, body = db.execute('SELECT name, body FROM rule WHERE r=?', (n,)).fetchone()
            return name, json.loads(body)

        def select(phase, graph):
            ids = sorted(indexes[phase].candidate_ids(graph))
            rules = dict(read_rule(n) for n in ids)
            self.rules.update(rules)
            return rules

        self.infer = match.session_predictor(pack, phases, packs, select_rules=select)

    def one(self, job, refs):
        with sentence_matching_cache(), sentence_inputs(job, self.pack['schema']) as (index, text, syntax, ne):
            if self.mode == 'verify':
                return index, self._verify(index, text, syntax, ne, refs)
            return index, self._matches(text, syntax, ne)

    def _matches(self, text, syntax, ne):
        from learning_stage.dependency_discovery import FEATURE_LAYERS
        from reasoning_stage.service_request_matching import GraphContext

        hits = set()
        for phase, resources, index in self.roots:
            context = GraphContext(text, resources, syntax, ner=ne, pos_generalization=True)
            try:
                if 'cover_index' in self.pack:
                    hits.update(index.hits(context.graph))
                    continue
                hits.update(context.root_matches(phase['kinds'][0], resources, FEATURE_LAYERS,
                                                 query_index=index, compact=True))
            finally:
                context.release_query_cache()
        return sorted(hits)

    def _verify(self, index, text, syntax, ne, refs):
        if 'cover_index' in self.pack:
            self.rules.clear()
        answer = self.infer(text, syntax, ner=ne, index=index)
        result = check_sentence(refs, index, answer, self.rules)
        # Persist the final decision, not a full annotated request/frame per match.
        for pos in result['states']:
            del pos['matches']
        result['repair_states'] = PackedAudit(result['repair_states'])
        return result


_ENGINE = None


def _initialize(*args):
    global _ENGINE
    from multiprocessing.util import Finalize
    _ENGINE = Engine(*args)
    Finalize(_ENGINE, _ENGINE.stack.close, exitpriority=10)


def _batch(jobs):
    return [_ENGINE.one(*job) for job in jobs]


def scan(mode, pack, refs, rows, blobs, ner, workers, progress, ct_cache=None):
    """Stream MC results in input order, with one read-only index per worker."""
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    from itertools import islice
    import multiprocessing

    n = min(workers, len(rows))
    done = 0
    batch_size = MODEL_CHECKING_MATCHING_BATCH_SIZE

    def jobs():
        for row in rows:
            i = row['dataset_index']
            yield (i, row['text'], blobs[i], ner[i]), refs.for_sentence(i) if refs else None

    def report(batch):
        nonlocal done
        done += len(batch)
        if progress and (mode != 'root' or done % batch_size == 0 or done == len(rows)):
            progress(dict(stage='cover_' + mode, processed=done, total=len(rows)))
        return batch

    stream = jobs()
    if n <= 1:
        engine = Engine(mode, pack, ct_cache)
        with engine.stack:
            while block := list(islice(stream, batch_size)):
                yield from report([engine.one(*job) for job in block])
        return

    # Spawn instead of forking an initialized JVM/PyTorch instance.
    with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context('spawn'),
                             initializer=_initialize, initargs=(mode, pack, ct_cache)) as pool:
        pending = deque()
        while True:
            while len(pending) < 2 * n:
                group = list(islice(stream, batch_size))
                if not group:
                    break
                pending.append(pool.submit(_batch, group))
            if not pending:
                break
            yield from report(pending.popleft().result())


class MatchResults:
    """MC decisions: correct positions, wrong positions and same-BIO gold.

    A wrong position with same-BIO gold is conflict; without it, contradiction.
    RSO reads these indexes without comparing sentence annotations again.
    """
    def __init__(self, gold, rules):
        from reasoning_stage.service_request_matching import rule_priority
        self.ids = sorted(rules)
        self.num = {r: j for j, r in enumerate(self.ids)}
        self.feature_counts = [rule_priority(rules[r]) for r in self.ids]
        self.gold = sorted(gold)
        self.gid = {value: n for n, value in enumerate(self.gold)}
        self.by = defaultdict(list)
        for n, (i, a, b, _) in enumerate(self.gold):
            self.by[i, a, b].append(n)
        self.good = [frozenset()] * len(self.ids)
        self.wrong = self.good.copy()
        self.errors = {}
        self.same = []

    def add(self, i, a, b, label, r):
        j = self.num[r]
        g = self.gid.get((i, a, b, label))
        if g is not None:
            table, n = self.good, g
        else:
            table = self.wrong
            place = i, a, b
            n = self.errors.get(place)
            if n is None:
                n = self.errors[place] = len(self.same)
                self.same.append(tuple(self.by.get(place, ())))
        if not table[j]:
            table[j] = set()
        table[j].add(n)


def match_records(gold, rules, matches):
    """MC compares every matched output with gold; RSO receives these decisions."""
    result = MatchResults(gold, rules)
    for index, hits in matches:
        for start, end, label, rule_id in hits:
            result.add(index, start, end, label, rule_id)
    return result


def training_matches(rows, gold, rules, root, paths, ner, workers, progress, ct_cache, index_path):
    """Record every training match before applying the shared same-BIO priorities."""
    names = write_cover_index(index_path, rules)
    if workers is None:
        workers = automatic_workers(stage='MC matching', progress=progress)
    root = dict(root, cover_index=str(index_path))
    hits = scan('root', root, None, rows, paths, ner, workers, progress, ct_cache)
    return match_records(gold, rules, (
        (i, [(a, b, label, names[n]) for a, b, label, n in sentence])
        for i, sentence in hits
    ))


def optimize_by_feature(good, wrong, same, feature_counts, *, excluded=(), audit=None):
    """Only a higher-priority correct output at the same BIO can defend an error.
    same[w] lists gold positions at exactly that BIO; it is empty for contradiction.
    """
    missing = float("inf")
    blocked = set(excluded)
    live = [j for j in range(len(good)) if j not in blocked]
    steps = []
    while True:
        best = {}
        for j in live:
            for g in good[j]:
                if feature_counts[j] < best.get(g, missing):
                    best[g] = feature_counts[j]
        # A contradiction has no correct label at the same BIO, hence no defender.
        defenders = []
        for positions in same:
            priorities = (best.get(g, missing) for g in positions)
            defenders.append(min(priorities, default=missing))

        keep = []
        for j in live:
            if all(defenders[w] < feature_counts[j] for w in wrong[j]):
                keep.append(j)
        steps.append(dict(providers=len(live), gold=len(best), removed=len(live)-len(keep)))
        if len(keep) == len(live):
            break
        # Remove simultaneously, then reconsider rules whose defender was removed.
        live = keep
    if audit is not None:
        audit.update(method='all-candidates-error-closure', reachable=len(best),
                     retained_rules=len(live),
                     without_positive_MC_hit=sum(not good[j] for j in live))
    return set(live), set(best), steps, []


def select_rules(records, excluded=()):
    excluded = set(excluded)
    blocked = {records.num[r] for r in excluded if r in records.num}
    audit = {}
    kept, reachable, rounds, certificate = optimize_by_feature(
        records.good, records.wrong, records.same, records.feature_counts,
        excluded=blocked, audit=audit,
    )
    rules = {records.ids[j] for j in kept}
    positions = {records.gold[g] for g in reachable}
    trace = dict(closure=rounds, certificate=certificate, decisions=audit, excluded=sorted(excluded))
    return rules, positions, trace


def remove_conflicts(records, *, progress=None):
    if progress:
        progress(dict(stage='cover_select'))
    started = perf_counter()
    selected, expected, audit = select_rules(records)
    if progress:
        progress(dict(stage='cover_selected', seconds=round(perf_counter()-started, 3),
                      retained=len(selected)))
    return selected, expected, [dict(stage='terminal', **audit)]


def verify_model(pack, refs, rows, paths, ner, workers, progress, ct_cache, expected, *, annotated):
    """Replay the selected rules and verify exactly the outputs predicted by MC."""
    checked = []
    if workers is None:
        workers = automatic_workers(stage='MC verification', progress=progress)
    inputs = pack
    if workers > 1:
        from reasoning_stage.service_request_matching import validate_resources
        validate_resources(pack)
        database = Path(ct_cache).with_name('verified.sqlite')
        write_cover_index(database, pack['rules'], verification=True)
        inputs = {k: v for k, v in pack.items() if k not in ('rules', 'services')}
        inputs['cover_index'] = str(database)
    for index, result in scan('verify', inputs, refs, rows, paths, ner, workers, progress, ct_cache):
        actual = {(index, *p['span'], label) for p in result['states'] for label in p['predicted']}
        if not actual <= expected:
            raise ValueError(f'Final MC disagrees with RSO on sentence {index}: unexpected output')
        checked.append(result)
    state = calculate_loss(checked, pack['rules'], annotated=annotated)
    if (state['terminal_metrics']['tp'] != len(expected)
            or state['c_old'] or state['c_utterance']):
        raise ValueError('Selected rules and final MC disagree; model not published')
    return state


# Bounded matching caches shared by MC and blind Reasoning.
_active = ContextVar('sf_static_matching_cache', default=None)
_JSON_CHUNK = 1024 * 1024


def _compress_within(encoded, budget):
    """Keep oversized fixed JSON only if its compressed bytes fit the same cap."""
    limit = budget - getsizeof(b'') - 128
    if limit <= 0:
        return None
    compressor, output = zlib.compressobj(level=1), bytearray()
    view = memoryview(encoded)
    for start in range(0, len(view), _JSON_CHUNK):
        block = compressor.compress(view[start:start + _JSON_CHUNK])
        if len(output) + len(block) > limit:
            return None
        output.extend(block)
    block = compressor.flush()
    if len(output) + len(block) > limit:
        return None
    output.extend(block)
    return bytes(output)


def _update_compressed(result, encoded):
    """Hash the original JSON, without materialising its full decoded size."""
    decoder = zlib.decompressobj()
    view = memoryview(encoded)
    for start in range(0, len(view), 64 * 1024):
        pending = view[start:start + 64 * 1024]
        while pending:
            result.update(decoder.decompress(pending, _JSON_CHUNK))
            if decoder.unused_data:
                raise ValueError('Invalid compressed frozen input')
            pending = decoder.unconsumed_tail
    if not decoder.eof:
        raise ValueError('Incomplete compressed frozen input')


def retained_size(value, *, borrowed=()):
    """Count retained Python containers/objects, once per identity.

    Shared objects are counted again in different cache entries (conservative).
    Callers must exclude external caches and clear lazy caches before accounting.
    """
    # Explicit caller-owned inputs can be charged separately, once, rather
    # than once per sentence graph that only refers to them.
    seen, temporary_states = {id(obj) for obj in borrowed}, []
    def visit(obj):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        size = getsizeof(obj)
        children = getattr(type(obj), '__retained_children__', None)
        if children is not None:
            # Private compact records expose physical storage, not decoded
            # diagnostic views. This also accounts for their slotted fields.
            return size + sum(visit(v) for v in children(obj))
        if isinstance(obj, dict):
            return size + sum(visit(k) + visit(v) for k, v in obj.items())
        if isinstance(obj, (list, tuple, set, frozenset)):
            return size + sum(map(visit, obj))
        if '__getstate__' in type(obj).__dict__:
            state = obj.__getstate__()
            # Keep temporary state dictionaries alive until the traversal ends:
            # otherwise recycled ids could make unrelated graphs look shared.
            temporary_states.append(state)
            # Account for both the object's real dict and wrapper overhead;
            # externally owned bounded result caches are deliberately excluded.
            return size + getsizeof(vars(obj)) + 512 + visit(state)
        if hasattr(obj, '__dict__') and not callable(obj):
            return size + visit(vars(obj))
        return size
    return visit(value)


class _StaticCache:
    def __init__(self, max_bytes=64 * 1024 * 1024, max_entries=512):
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self.inputs, self.values = OrderedDict(), OrderedDict()
        self.input_bytes = self.value_bytes = 0
        # Reuse references, limiting the encoded copies separately.
        self.shared = {}
        self.shared_json = {}
        self.shared_compressed = {}
        # Both storage formats count against the same encoding budget.
        self.shared_json_bytes = 0

    def share(self, obj):
        """Account for shared roots once; they stay pinned until the operation closes."""
        identity = id(obj)
        if identity in self.shared:
            assert self.shared[identity][0] is obj
            return
        if len(self.shared) >= min(16, self.max_entries // 2):
            return
        entry = self.inputs.pop(identity, None)
        if entry is not None:
            assert entry[0] is obj
            self.input_bytes -= entry[2]
            fingerprint = entry[1]
        encoded = key(obj).encode()
        if entry is None:
            fingerprint = sha256(encoded).hexdigest()
        budget = self.max_bytes - self.shared_json_bytes
        compressed = False
        if getsizeof(encoded) + 128 > budget:
            # Large DD tables can exceed the encoding cap while containing
            # mostly repeated JSON keys. Compression is only storage: every
            # wrapper hashes exactly the same uncompressed canonical bytes.
            encoded = _compress_within(encoded, budget)
            compressed = True
        while self.inputs and len(self.inputs) + len(self.shared) >= self.max_entries:
            self._remove_input()
        if encoded is not None:
            (self.shared_compressed if compressed else self.shared_json)[identity] = encoded
            self.shared_json_bytes += getsizeof(encoded) + 128
        self.shared[identity] = obj, fingerprint

    def _borrowed(self):
        return (entry[0] for entry in self.shared.values())

    def digest(self, value):
        if not self.shared_json and not self.shared_compressed:
            return digest(value)
        result = sha256()
        def emit(obj, depth=0):
            nonlocal result
            encoded = self.shared_json.get(id(obj))
            if encoded is not None or id(obj) in self.shared_compressed:
                assert self.shared[id(obj)][0] is obj
                # Trusted runs keep small SHA states, not decoded DD copies.
                # A checkpoint includes the exact preceding JSON prefix: copy
                # it, then hash the changing suffix as usual. Published hashes
                # remain byte-for-byte canonical SHA256, including all DD data.
                checkpoints = getattr(self, 'hash_prefixes', None)
                token = (id(obj), result.digest()) if checkpoints is not None else None
                saved = checkpoints.get(token) if checkpoints is not None else None
                if saved is not None:
                    result = saved.copy()
                    checkpoints.move_to_end(token)
                else:
                    if encoded is not None:
                        result.update(encoded)
                    else:
                        _update_compressed(result, self.shared_compressed[id(obj)])
                    if checkpoints is not None:
                        if len(checkpoints) >= 128:
                            checkpoints.popitem(last=False)
                        checkpoints[token] = result.copy()
            # Split only model wrappers, not every leaf of a rule/parse tree.
            # Unrecognised or deeper structures use the normal C JSON encoder.
            elif (depth < 4 and isinstance(obj, dict) and
                  obj.keys() & {'schema', 'recognition', 'services', 'dd_distribution'}):
                result.update(b'{')
                for i, (name, child) in enumerate(sorted(obj.items())):
                    if i:
                        result.update(b',')
                    # Preserve JSON's spelling of non-string keys as well.
                    field = key(name) if isinstance(name, str) else key({name: None})[1:-6]
                    result.update(field.encode()); result.update(b':')
                    emit(child, depth+1)
                result.update(b'}')
            elif depth < 4 and isinstance(obj, (list, tuple)) and len(obj) <= 8:
                result.update(b'[')
                for i, child in enumerate(obj):
                    if i:
                        result.update(b',')
                    emit(child, depth+1)
                result.update(b']')
            else:
                for chunk in canonical_chunks(obj):
                    result.update(chunk)
        emit(value)
        return result.hexdigest()

    def _remove_input(self):
        _, (obj, fingerprint, size) = self.inputs.popitem(last=False)
        self.input_bytes -= size
        if self.digest(obj) != fingerprint:
            raise ValueError('Frozen matching input mutated during cached operation')

    def fingerprint(self, obj):
        identity = id(obj)
        shared = self.shared.get(identity)
        if shared is not None:
            assert shared[0] is obj
            return shared[1]
        entry = self.inputs.get(identity)
        if entry is not None:
            assert entry[0] is obj
            self.inputs.move_to_end(identity)
            return entry[1]
        fingerprint = self.digest(obj)
        size = retained_size(obj, borrowed=self._borrowed()) + 256
        if self.max_entries and size <= self.max_bytes:
            while self.inputs and (len(self.inputs) + len(self.shared) >= self.max_entries or
                                   self.input_bytes + size > self.max_bytes):
                self._remove_input()
            if (len(self.inputs) + len(self.shared) < self.max_entries and
                    self.input_bytes + size <= self.max_bytes):
                self.inputs[identity] = obj, fingerprint, size
                self.input_bytes += size
        return fingerprint

    def memo(self, token, compute):
        entry = self.values.get(token)
        if entry is not None:
            self.values.move_to_end(token)
            return entry[0]
        value = compute()
        size = retained_size((token, value), borrowed=self._borrowed()) + 256
        if size <= self.max_bytes:
            while self.values and (len(self.values) >= 32768 or self.value_bytes + size > self.max_bytes):
                _, (_, old_size) = self.values.popitem(last=False)
                self.value_bytes -= old_size
            self.values[token] = value, size
            self.value_bytes += size
        return value

    def close(self):
        try:
            while self.inputs:
                self._remove_input()
            for obj, fingerprint in self.shared.values():
                if digest(obj) != fingerprint:
                    raise ValueError('Frozen matching input mutated during cached operation')
        finally:
            self.inputs.clear()
            self.values.clear()
            self.shared.clear()
            self.shared_json.clear()
            self.shared_compressed.clear()
            self.shared_json_bytes = 0
            self.input_bytes = self.value_bytes = 0


class _RunCache(_StaticCache):
    """Private run: key by identity and retain inputs until eviction to prevent ID reuse."""
    _TASK_VALUES = frozenset((
        'matching_channel_schema', 'matching_channel_enabled', 'recognition_channels',
        'semantic_hybrid_forms', 'model_ner_schema', 'validated_dd_distribution',
        'validated_sf_services', 'validated_service_view_group', 'sf_endpoint_recognition',
        'matching_channel_resources',
    ))

    def __init__(self, *, max_values=32768, **kwargs):
        super().__init__(**kwargs)
        # Preserve the original memo-entry count. The 512 input-fingerprint
        # slots are not the value capacity: one tree has many span/POS entries.
        self.max_values = max_values
        self.hash_prefixes = OrderedDict()
        self.phase_tokens = {}
        self.validations = {}
        self.sentence_values = None
        self.sentence_inputs = None

    def share(self, obj):
        identity = id(obj)
        if identity in self.shared or len(self.shared) >= min(16, self.max_entries // 2):
            return
        fingerprint = sha256()
        budget = self.max_bytes - self.shared_json_bytes
        compressor = zlib.compressobj(level=1)
        encoded = bytearray()
        for chunk in canonical_chunks(obj):
            fingerprint.update(chunk)
            if encoded is not None:
                block = compressor.compress(chunk)
                if len(encoded) + len(block) + 256 <= budget:
                    encoded.extend(block)
                else:
                    encoded = None
        if encoded is not None:
            encoded.extend(compressor.flush())
            if len(encoded) + 256 <= budget:
                encoded = bytes(encoded)
                self.shared_compressed[identity] = encoded
                self.shared_json_bytes += getsizeof(encoded) + 128
        self.inputs.pop(identity, None)
        self.shared[identity] = obj, fingerprint.hexdigest()

    def fingerprint(self, obj):
        identity = id(obj)
        inputs = self.inputs if self.sentence_inputs is None else self.sentence_inputs
        entry = self.shared.get(identity) or inputs.get(identity)
        if entry is not None:
            assert entry[0] is obj
            return entry[1]
        fingerprint = self.digest(obj)
        if self.max_entries:
            if len(inputs) >= self.max_entries:
                inputs.popitem(last=False)
            inputs[identity] = obj, fingerprint, 0
        return fingerprint

    def cached_value(self, namespace, inputs, arguments, compute):
        inputs = tuple(inputs)
        token = namespace, tuple(map(id, inputs)), arguments
        values = (self.sentence_values if self.sentence_values is not None
                  and namespace not in self._TASK_VALUES else self.values)
        if (namespace in ('validated_ner', 'model_ner_schema') and inputs and
                all(id(v) in self.shared for v in inputs)):
            if token not in self.validations:
                self.validations[token] = compute()
            return self.validations[token]
        if namespace == 'matching_channel_resources':
            # One current pack per phase. Unchanged phases survive an R edit;
            # a changed phase releases its previous pack, rather than retaining
            # every historical R in the general memo cache.
            phase = arguments[0]
            previous = self.phase_tokens.get(phase)
            if previous != token:
                self.values.pop(previous, None)
                self.phase_tokens[phase] = token
        entry = values.get(token)
        if entry is not None:
            assert all(a is b for a, b in zip(inputs, entry[1]))
            values.move_to_end(token)
            return entry[0]
        value = compute()
        if self.max_values:
            if len(values) >= self.max_values:
                values.popitem(last=False)
            values[token] = value, inputs
        return value

    def close(self):
        self.inputs.clear()
        self.values.clear()
        self.validations.clear()
        self.hash_prefixes.clear()
        self.phase_tokens.clear()
        self.shared.clear()
        self.shared_json.clear()
        self.shared_compressed.clear()
        self.shared_json_bytes = self.input_bytes = self.value_bytes = 0


def runtime_trusted():
    return isinstance(_active.get(), _RunCache)


@contextmanager
def sentence_matching_cache():
    """Reuse sentence details across phases, release it before the next sentence."""
    cache = _active.get()
    if not isinstance(cache, _RunCache) or cache.sentence_values is not None:
        yield
        return
    cache.sentence_values, cache.sentence_inputs = OrderedDict(), OrderedDict()
    try:
        yield
    finally:
        cache.sentence_values = cache.sentence_inputs = None


@contextmanager
def static_matching_cache(*, enabled=True, fresh=False, trusted=None):
    """Share a bounded read-only cache, or isolate a cold operation's cache.

    A fresh scope restores the caller's cache on exit, including on failure.
    Strict scopes validate input hashes; private trusted scopes avoid repeated
    mutation guards and deep-size accounting. Fresh scopes inherit that mode.
    ``enabled=False`` remains the fully uncached diagnostic/oracle path.
    """
    parent = _active.get()
    owned = enabled and (fresh or parent is None)
    if trusted is None:
        trusted = runtime_trusted()
    cache = parent if enabled else None
    if owned:
        cache = _RunCache() if trusted else _StaticCache()
    token = _active.set(cache)
    try:
        yield cache
    finally:
        _active.reset(token)
        if owned:
            cache.close()


def frozen_digest(value):
    cache = _active.get()
    return cache.fingerprint(value) if cache is not None else digest(value)


def shared_digest(value):
    """Canonical SHA256; only Task-fixed JSON chunks are reused, no new input retained.

    Strict scopes check shared inputs with a fresh full digest at their boundary.
    Private runtime scopes rely on immutable ownership and explicit R changes.
    The bounded-depth encoder falls back to the normal encoder for deeper data.
    """
    cache = _active.get()
    return cache.digest(value) if cache is not None else digest(value)


def share_static_inputs(*values):
    """Bounded ownership of explicitly common inputs; no cache across calls."""
    cache = _active.get()
    if cache is not None:
        for value in values:
            cache.share(value)


def static_value(namespace, inputs, arguments, compute):
    """Private immutable result, keyed by input versions and actual span arguments.

    Strict scopes use content hashes; trusted runtime scopes pin input identities.
    """
    cache = _active.get()
    if cache is None:
        return compute()
    if isinstance(cache, _RunCache):
        return cache.cached_value(namespace, inputs, arguments, compute)
    token = namespace, tuple(cache.fingerprint(obj) for obj in inputs), arguments
    return cache.memo(token, compute)


def graph_fingerprint(protocol, text, schema, recognition, syntax, ner, pos):
    # Keep the published audit fingerprint byte-for-byte unchanged. Component
    # fingerprints are only a memo key, never a replacement details format.
    return static_value('graph_fingerprint', (schema, recognition, syntax, ner),
        (protocol, text, pos), lambda: shared_digest([protocol, text, schema, recognition, syntax, ner, pos]))
