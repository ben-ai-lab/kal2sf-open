"""NLP Module — Learning (3) training results and Reasoning (1) blind analysis."""

from __future__ import annotations
from collections import Counter, deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import cycle
import json
import os
from pathlib import Path
import socket
import zlib

from filelock import FileLock

from knowledge_base.Services_read import digest, file_hash, load as read_json
from knowledge_base.Services_store import save as write_json
from learning_stage.parallelism import parallel_nlp
from nlp_module.NLP_settings import CORENLP_MEMORY, STANZA_NLP_CACHE, TORCH_THREADS
from nlp_module.NLP_stanza_toolkit import RawParser, SENTENCE_INPUT_POLICY, ner_text


INPUT_PROTOCOL = 'formal-live-ct-stanza-ww-multi-ne20-keep-articles-gap2-no-and-or-v9-no-lemma+' + SENTENCE_INPUT_POLICY
NLP_FILES = ('NER.jsonl', 'Stanza.jsonl', 'UD.jsonl')


def parser_config():
    from nlp_module.NLP_stanza_toolkit import K_BEST, STANZA_DA, _CONVERTER_CLASSPATH
    return dict(classpath=_CONVERTER_CLASSPATH, k_best=K_BEST, memory=CORENLP_MEMORY,
                start_server=True, include_enhanced=False, backend=STANZA_DA)


def owned_parser_config(config):
    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1', 0))
        port = reservation.getsockname()[1]
    return dict(config, endpoint=f'http://localhost:{port}', start_server=True)


def live_parser(config):
    from nlp_module.NLP_stanza_toolkit import ParserConfig
    return RawParser(ParserConfig(**owned_parser_config(config)))


@lru_cache(maxsize=8)
def _corenlp_hashes(stamps):
    return {name: file_hash(name) for name, _size, _mtime in stamps}


def corenlp_identity(classpath=None):
    """One Java resource identity shared by derived caches and result receipts."""
    from nlp_module.NLP_stanza_toolkit import CORENLP_RESOURCE_PROTOCOL, _CONVERTER_CLASSPATH
    cp = classpath or _CONVERTER_CLASSPATH
    jars = []
    for part in cp.split(os.pathsep):
        path = Path(part)
        candidates = path.parent.glob('stanford-corenlp-*.jar') if path.name == '*' else [path]
        jars.extend(p.resolve() for p in candidates if p.is_file() and p.suffix == '.jar'
                    and not any(s in p.name for s in ('-models', '-sources', '-javadoc')))
    stamps = []
    for path in sorted(set(jars)):
        stat = path.stat()
        stamps.append((str(path), stat.st_size, stat.st_mtime_ns))
    return dict(protocol=CORENLP_RESOURCE_PROTOCOL, classpath=cp,
                jars_sha256=dict(_corenlp_hashes(tuple(stamps))))


def _brackets(node):
    if isinstance(node, str):
        return node
    return '(' + node['label'] + ' ' + ' '.join(map(_brackets, node['children'])) + ')'


@contextmanager
def nlp_outputs(directory, *, stanza_name='Stanza.jsonl', ner_settings=None):
    """Only internal preparation and debug reports need the extra Stanza view."""
    with ExitStack() as stack:
        def output(name):
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            return stack.enter_context(path.open('w', encoding='utf-8'))

        ner, ud = output('NER.jsonl'), output('UD.jsonl')
        stanza = output(stanza_name) if stanza_name else None

        def write(index, text, annotation, syntax, constituents):
            def emit(stream, **data):
                row = dict(dataset_index=index, text=annotation['text'] if stream is ner else text, **data)
                stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')

            candidates = annotation['candidates']
            entities = annotation['unique_entities']
            if ner_settings is not None:
                from nlp_module.named_entity_recognition import path_limit, ranked_entities
                limit = path_limit(annotation, ner_settings)
                candidates = candidates[:limit]
                entities = ranked_entities(entities, limit)
            emit(ner, tokens=annotation['tokens'], candidates=candidates, entities=entities)
            trees = syntax['trees']
            first = trees[0] if trees else None
            spans = first['spans'] if first else []
            words = [text[a:b] for a, b in spans]
            if stanza:
                emit(stanza, words=words, spans=spans, pos=first['pos'] if first else [],
                     constituency=_brackets(first['node']) if first else None, gvc=constituents)
            emit(ud, words=words, spans=spans,
                 trees=[{k:t[k] for k in ('tree_id', 'parse_score', 'edges', 'basic_deprels')} for t in trees])

        yield write


def nlp_cache_key(files, options):
    root = Path(__file__).resolve().parents[1]
    return digest([options, {name: file_hash(root/name) for name in files}])


class NLPResultCache:
    """One complete result per exact input/version; corrupt or missing entries are regenerated."""
    def __init__(self, directory, version):
        self.directory, self.version = Path(directory), version
        self.hits = self.generated = 0

    def path(self, inputs):
        return self.directory / (digest([self.version, inputs]) + '.json.gz')

    def read(self, inputs):
        try:
            saved = read_json(self.path(inputs))
            value = saved['value']
            checksum = saved['sha256']
        except (FileNotFoundError, gzip.BadGzipFile, zlib.error, EOFError, ValueError, KeyError, TypeError):
            # Only missing or corrupt cache entries can be regenerated.
            return None
        if checksum != digest(value):
            return None
        return value

    def locked(self, inputs):
        self.directory.mkdir(parents=True, exist_ok=True)
        return FileLock(self.path(inputs).with_suffix('.lock'))

    def get(self, inputs, generate, validate=None):
        with self.locked(inputs):
            value = self.read(inputs)
            if value is not None and validate is not None:
                try:
                    validate(value)
                except (ValueError, KeyError, TypeError):
                    value = None
            if value is not None:
                self.hits += 1
                return value
            value = generate()
            if validate is not None:
                validate(value)
            write_json(self.path(inputs), dict(sha256=digest(value), value=value))
            self.generated += 1
            return value


class CachedNER:
    """Learning and Reasoning reuse the same native NER, before ROC or BIO filtering."""
    def __init__(self, decoder, identity=None, directory=STANZA_NLP_CACHE):
        self.provider = decoder(cache_dir=None, memory_entries=1)
        self.identity = self.provider.prepare() if identity is None else identity
        version = nlp_cache_key(['nlp_module/named_entity_recognition.py', 'nlp_module/NLP_settings.py',
                                    'nlp_module/NLP_stanza_toolkit.py'], self.identity)
        self.cache = NLPResultCache(Path(directory)/'ner', version)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.provider.close()

    def __call__(self, text):
        def validate(value):
            self.provider.validate_annotation(text, value)
            if value['provider'] != self.identity:
                raise ValueError('Cached NER results does not match the model.')
        return self.cache.get(text, lambda: self.provider(text), validate)


class CachedParser(RawParser):
    """Cache raw trees, explicit DA constraints and blind constituents separately."""
    def __init__(self, config, *, shared_server=False, directory=STANZA_NLP_CACHE):
        super().__init__(config, shared_server=shared_server)
        from nlp_module.NLP_stanza_toolkit import backend_identity, STANZA_DA_ASSETS
        identity = [backend_identity(), STANZA_DA_ASSETS, config.k_best,
                    config.include_enhanced, corenlp_identity(config.classpath)]
        version = nlp_cache_key([
            'nlp_module/NLP_stanza_toolkit.py', 'nlp_module/NLP_entry.py',
            'nlp_module/constituency_tree.py', 'nlp_module/BIO_tagging_DA.py',
            'nlp_module/universal_dependency.py',
            'nlp_module/NLP_settings.py'], identity)
        self.directory = Path(directory)
        self.cache = NLPResultCache(self.directory/'syntax', version)
        from threading import RLock
        self.session_lock = RLock()
        self.gvc = None

    def __enter__(self):
        return self  # Do not launch Java or Stanza for cache hits.

    def live(self):
        with self.session_lock:
            if self.client is None:
                super().__enter__()
            return self.client

    def _generate(self, method, *args):
        with self.session_lock:
            self.live()
            return method(*args)

    def parse(self, text):
        self.gvc = None
        return self.cache.get(['raw', text],
            lambda: self._generate(super(CachedParser, self).parse, text))

    def parse_constrained(self, text, constraints):
        return self.cache.get(['DA', text, constraints],
            lambda: self._generate(super(CachedParser, self).parse_constrained, text, constraints))

    def cached_constituents(self, tagged):
        return self.cache.get(['constituents', tagged],
            lambda: self.live().scored_blind_constituents(tagged))

    def boundary_constituents(self, text, seed_tree):
        spans, trees = self.cache.get(['boundary', text, seed_tree['spans'], seed_tree['pos']],
            lambda: self._generate(super(CachedParser, self).boundary_constituents, text, seed_tree))
        self.gvc = dict(spans=spans, trees=[dict(tree=_brackets(node), score=score)
                                          for node, score in trees])
        return spans, trees


def cached_parser(config, directory=STANZA_NLP_CACHE):
    from nlp_module.NLP_stanza_toolkit import ParserConfig
    return CachedParser(ParserConfig(**owned_parser_config(config)), directory=directory)


# 逐句缓存读取

class IndexedSentenceData(Mapping):
    """Sealed sentence files: keep paths and digests, never a decoded Task.

    Recheck the bytes actually consumed on a cache miss. At most the last
    decoded sentence is borrowed; no open descriptors or global cache.
    """
    def __init__(self, entries):
        self.entries = entries
        self.last = None

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)

    def __contains__(self, i):
        return i in self.entries

    def __getitem__(self, i):
        if self.last is None or i != self.last[0]:
            path, expected = self.entries[i]
            payload = path.read_bytes()
            if sha256(payload).hexdigest() != expected:
                raise ValueError(f'Cached results changed for sentence {i}.')
            decode = gzip.decompress if path.suffix == '.gz' else zlib.decompress
            self.last = i, json.loads(decode(payload))
        return self.last[1]

    def subset(self, indices):
        return IndexedSentenceData({i:self.entries[i] for i in indices})


def get_task_nlp_data(rows, manifest, *, progress=None):
    """Read this Task's existing trees, or generate only the missing sentences."""
    from learning_stage.MWE_detection import sentence_mwe_selection
    from nlp_module.BIO_tagging_DA import prepare_training_syntax
    from nlp_module.NLP_stanza_toolkit import validate_sentence_syntax

    runtime = manifest['runtime']
    by_index, concepts = runtime['training_mwes'], runtime['concepts']
    config = manifest['parser_config']
    syntax = runtime.get('indexed_syntax')
    if syntax is None:
        syntax, missing = {}, []
        for row in rows:
            index = row['dataset_index']
            entry = runtime.get('prepared_syntax', {}).get(index)
            if entry is None:
                missing.append(row)
            else:
                syntax[index] = unpack_prepared(row, entry, concepts['syntax_sha256'][str(index)])

        def parsed(count, total):
            if progress:
                progress(dict(stage='task_parse', completed=count, total=total))

        options = dict(parser_config=config, registry=concepts['registry'],
                       mwes_by_index={r['dataset_index']: by_index[r['dataset_index']] for r in missing})
        if missing and runtime.get('syntax') is None:
            with live_parser(config) as parser:
                raw = RawSyntax(missing, parser, on_parse=parsed)
                syntax.update(prepare_training_syntax(missing, raw, parser_client=parser.client, **options))
        elif missing:
            options['parser_config'] = owned_parser_config(config)
            raw = {r['dataset_index']: runtime['syntax'][r['dataset_index']] for r in missing}
            syntax.update(prepare_training_syntax(missing, raw, **options))

    if set(syntax) != {r['dataset_index'] for r in rows}:
        raise ValueError('Tree cache must cover exactly the requested sentences')
    mwes = {}
    for row in rows:
        index = row['dataset_index']
        saved = validate_sentence_syntax(row['text'], syntax[index])
        if concepts['syntax_sha256'].get(str(index)) != digest(saved):
            raise ValueError(f'Tree cache differs from Concept results: {index}')
        plan = saved['diagnostics']['mwe_da_df']['plan']
        mwes[index] = sentence_mwe_selection(row['text'], saved['trees'], plan['vocabulary'])
    return syntax, mwes, runtime['ner'], concepts


def training_parser(parser, config, registry, by_index):
    """Use the same labelled Set/MWE results for Concept fitting and Learning."""
    from nlp_module.BIO_tagging_DA import prepare_training_syntax
    from learning_stage.concept_identification import analyze_training
    version = nlp_cache_key(['learning_stage/concept_identification.py', 'learning_stage/MWE_detection.py',
        'nlp_module/NLP_stanza_toolkit.py', 'nlp_module/NLP_entry.py', 'nlp_module/BIO_tagging_DA.py'],
        [parser.cache.version, config, registry])
    cache = NLPResultCache(parser.directory/'training_set_mwe', version)

    def prepare(row):
        i = row['dataset_index']
        occurrences = by_index[i]

        def generate():
            # The shared parser keeps scores and CT for its last sentence only.
            with parser.session_lock:
                seed = parser.parse(row['text'])
                trees = prepare_training_syntax([row], {i:seed}, parser_config=config,
                    parser_client=parser.live(), registry=registry, mwes_by_index={i: occurrences})
            record = analyze_training([row], trees, registry=registry)['records'][0]
            return dict(syntax=trees[i], record=record)
        return cache.get([row, occurrences], generate)
    return cache, prepare


def prepare_snips_nlp(rows, training_mwes, concepts, config, work, *, progress=None):
    """Build and bind sentence results in input order, without holding a whole Task of trees."""
    import torch
    from nlp_module.named_entity_recognition import SNIPSRankedNER
    from nlp_module.NLP_stanza_toolkit import syntax_token_records
    torch.set_num_threads(TORCH_THREADS)
    from nlp_module.named_entity_recognition import select_training_ne, TRAINING_MC_VIEW

    class TrainingNER(SNIPSRankedNER):
        # Two pending sentences plus one prefetched. Share scores, never DA decisions.
        @lru_cache(maxsize=3)
        def _emissions(self, text):
            return super()._emissions(text)

    trees, ner, training_ne = {}, {}, {}
    def build(row, ann, parser):
        i, text = row['dataset_index'], row['text']
        chosen = select_training_ne(row, ann, bundle['schema'], provider.provider, constrained)
        saved = prepare(row)
        syntax, record = saved['syntax'], saved['record']
        sp, np = work/f'{i}.zlib', work/f'{i}.json.gz'
        sp.write_bytes(_pack_syntax(syntax))
        write_json(np, ann)
        tokens = syntax_token_records(text, syntax['trees'][0]) if syntax['trees'] else None
        hashes = dict(training_rows=digest(row), syntax_sha256=digest(syntax),
                      ner_sha256=digest(ann), token_sha256=digest(tokens))
        return i, (sp,file_hash(sp)), (np,file_hash(np)), chosen, record, hashes, (i, text, ann, syntax, None)

    with cached_parser(config) as parser, CachedNER(TrainingNER) as provider, nlp_outputs(work) as write:
        # Bind the actual local decoder only when sentence results is needed.
        identity = provider.identity
        schema = {name: dict(info, ner_provider=identity) for name, info in concepts['schema'].items()}
        bundle = dict(concepts, schema=schema, ner_provider=identity, records=[], training_rows={},
                      syntax_sha256={}, token_sha256={}, ner_sha256={})
        constrained = NLPResultCache(STANZA_NLP_CACHE/'training_ne_da', digest([TRAINING_MC_VIEW, identity]))
        derived, prepare = training_parser(parser, config, concepts['registry'], training_mwes)
        results = sentence_nlp_data(rows, provider, parser, build, parallel=parallel_nlp())
        for j, (i, sp, np, chosen, record, hashes, outputs) in enumerate(results, 1):
            write(*outputs)
            trees[i], ner[i], training_ne[i] = sp, np, chosen
            bundle['records'].append(record)
            for field, value in hashes.items():
                bundle[field][str(i)] = value
            if progress:
                progress(dict(stage='nlp', processed=j, total=len(rows),
                              ner_hits=provider.cache.hits, da_hits=constrained.hits, tree_hits=derived.hits))
    bundle['sha256'] = digest(bundle)
    return dict(concepts=bundle, training_mwes=training_mwes, indexed_syntax=IndexedSentenceData(trees),
                ner=IndexedSentenceData(ner), training_ne=training_ne)


# 逐句并行与缓存读取

def sentence_nlp_data(rows, recognize, owner, process, *, parallel):
    if not parallel or len(rows) < 2:
        for row in rows:
            yield process(row, recognize(ner_text(row)), owner)
        return

    def run(row, ne, parser):
        try:
            return process(row, ne, parser)
        except Exception as exc:
            raise RuntimeError(f"Tree preparation failed for sentence {row['dataset_index']}: "
                               f"{type(exc).__name__}: {exc}") from exc

    # Parallel cache reads and serialization; only one live Stanza parser for cache misses.
    from contextlib import nullcontext
    peer_context = nullcontext(owner) if isinstance(owner, CachedParser) else RawParser(owner.config, shared_server=True)
    with peer_context as peer, ThreadPoolExecutor(1) as first, ThreadPoolExecutor(1) as second:
        pending = deque()
        for row, (lane, parser) in zip(rows, cycle(((first, owner), (second, peer)))):
            try:
                ann = recognize(ner_text(row))
            except Exception as exc:
                raise RuntimeError(f"NE failed for sentence {row['dataset_index']}: "
                                   f"{type(exc).__name__}: {exc}") from exc
            if len(pending) == 2:
                yield pending.popleft().result()
            pending.append(lane.submit(run, row, ann, parser))
        for future in pending:
            yield future.result()


class RawSyntax(Mapping):
    """Cache repeated sentences until their last use, decoding a fresh copy per row."""
    def __init__(self, rows, parser, *, on_parse=None):
        self.rows = {r['dataset_index']:r for r in rows}
        self.parser = parser
        self.cache = {}
        self.on_parse = on_parse
        self.remaining = Counter(r['text'] for r in rows)
        self.completed = 0

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from nlp_module.NLP_stanza_toolkit import validate_sentence_syntax
        text = self.rows[index]['text']
        if text in self.cache:
            saved = _unpack_syntax(self.cache[text])
        else:
            saved = self.parser.parse(text)
            if self.remaining[text] > 1:
                self.cache[text] = _pack_syntax(saved)
        self.remaining[text] -= 1
        if self.remaining[text] == 0:
            self.cache.pop(text, None)
        self.completed += 1
        if self.on_parse:
            self.on_parse(self.completed, len(self.rows))
        return validate_sentence_syntax(text, saved)


def unpack_prepared(row, entry, expected_sha256):
    """Verify both gold-bound training input and the global frozen tree hash."""
    from nlp_module.NLP_stanza_toolkit import validate_sentence_syntax
    if entry['row_sha256'] != digest(row):
        raise ValueError('The prepared tree does not match the training sentence or its labels.')
    syntax = _unpack_syntax(entry['payload'])
    if digest(syntax) != expected_sha256:
        raise ValueError('The prepared tree does not match the Concept data.')
    return validate_sentence_syntax(row['text'], syntax)


def _pack_syntax(syntax):
    return zlib.compress(json.dumps(syntax, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), 1)


def _unpack_syntax(payload):
    return json.loads(zlib.decompress(payload))


def blind_seed(text, model, syntax, ner, ner_provider, parser, *, source_text=None):
    """(1) NLP Module: Named Entity Recognition and original sentence syntax."""
    from nlp_module.NLP_stanza_toolkit import validate_sentence_syntax
    from nlp_module.named_entity_recognition import blind_annotation, reasoning_provider_for, validate_model_ner
    validate_sentence_syntax(text, syntax)
    resources = model['resources']
    schema = resources['schema']
    source = source_text if source_text is not None else text
    if ner is None:
        provider = ner_provider if ner_provider is not None else reasoning_provider_for(schema)
        ner = provider(source)
    ner = blind_annotation(ner, schema=schema, reasoning=True)
    validate_model_ner(schema, ner, text=source, allow_reasoning=True)
    return syntax, ner
