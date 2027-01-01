"""(4) Dependency Discovery — score Cat paths, then expand them into Concept Services."""

from __future__ import annotations
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import product
import json
from math import isclose, isfinite, sqrt
from typing import NamedTuple
import unicodedata

from knowledge_base.Services_read import PIPELINE_PROTOCOL, digest, key
from knowledge_base.Services_store import FrozenFramePool, PackedAudit, compile_sf_knowledge
from learning_stage.concept_identification import (
    ROOT_CONCLUSION, STRUCTURE_PROTOCOL, channel_schema, concept_id, identity,
    lexical_id, root_observation, service_features, uses_pos,
)
from nlp_module.NLP_stanza_toolkit import allows_span, surface_tokens
from nlp_module.universal_dependency import labeled_basic_edges
from rule_set_optimization.remove_hallucination_rules import static_value


PREPARED_PROTOCOL = "kal2-prepared-task-dd-v26-cat"
GENERATION_PROTOCOL = 'sf-basic-paths-no-of-v26-cat-before-roc'
MAX_GENERATION_DEPTH = 2
FEATURE_LAYERS = tuple(range(MAX_GENERATION_DEPTH + 1))
PROTOCOL = 'basic-ud-phrase-heads-features-per-hop-v43'


def _template_index(templates, condition_count):
    """Restrict provenance collection to previously discovered rule identities."""
    index = defaultdict(list)
    for rule in templates.values():
        deps = rule['deps']
        if len(deps) > 1:
            continue
        atoms = _parsed_atoms(deps)
        if rule['condition_count'] != sf_feature_count(deps):
            raise ValueError('Invalid SF template feature count')
        if condition_count is not None and rule['condition_count'] != condition_count:
            continue
        if not all(_rule_dep_allowed(atom) for atom in atoms.values()):
            continue
        centre = rule['target_kind'], rule['target'], key(rule['base']), rule.get('conclusion_mode')
        index[centre].append(tuple(deps))
    return index


def _frame_patterns(frame, condition_count, templates):
    if templates is None:
        yield from dependency_patterns(frame, condition_count=condition_count, for_rules=True)
        if condition_count in (None, 0):
            yield ()  # Independent rules have a centre but no dependency edges.
        return

    validate_atoms(frame['deps'])
    available = set(frame['deps'])
    for deps in templates:
        if available.issuperset(deps) and same_path(deps, frame.get('paths', {})):
            yield deps


def _generate_patterns(observations, schema, *, condition_count=None, source_ids=None, templates=None):
    """Group Cat paths by rule and collect the trees supporting each occurrence."""
    if condition_count is not None and condition_count not in FEATURE_LAYERS:
        return {}
    if templates is not None:
        templates = _template_index(templates, condition_count)

    rules = {}
    source_metadata = {}
    for ob in observations:
        if source_ids is not None and ob['observation_id'] not in source_ids:
            continue
        kind = ob['target_kind']
        if kind != 'regular':
            raise ValueError('Only ordinary Set rules are supported')
        is_root = root_observation(ob)
        if is_root:
            expected = identity(ob['target'])
            if any(ob.get(k) != v for k, v in expected.items()):
                raise ValueError('Stale Root Set identity; regenerate HSA/frames from saved syntax')
        mode = ROOT_CONCLUSION if is_root else None
        target = ob['set_name'] if is_root else ob['target']
        if target not in schema:
            raise ValueError('Unknown training Cat: ' + target)
        base = center_base(target)
        source = ob['observation_id']
        metadata = {k:ob[k] for k in (
            'observation_id','dataset_index','sentence','char_span','surface','target','instance')}
        if is_root:
            metadata.update(set_name=ob['set_name'], concept_name=ob['concept_name'], full_sn=ob['target'])
        if source_metadata.setdefault(source, metadata) != metadata:
            raise ValueError('Source identity has inconsistent metadata: ' + source)

        options = None
        if templates is not None:
            options = templates.get((kind, target, key(base), mode), ())
        for frame in ob['frames']:
            if frame['base'] != base or 'center_features' in frame or 'observed_feature' in frame:
                raise ValueError('Expected a Cat frame, not an already projected Concept')
            for deps in _frame_patterns(frame, condition_count, options):
                rule_id = rid(base, deps, target, kind, mode)
                if rule_id not in rules:
                    rule = dict(service_id=rule_id, base=base, deps=sorted(deps),
                                target=target, target_kind=kind, condition_count=sf_feature_count(deps),
                                source_ids=[], source_trees={}, source_metadata={})
                    if is_root:
                        rule.update(conclusion_mode=mode, structure_protocol=STRUCTURE_PROTOCOL)
                    rules[rule_id] = rule
                rule = rules[rule_id]
                rule['source_trees'].setdefault(source, set()).update(frame['trees'])
                rule['source_metadata'][source] = metadata

    for rule in rules.values():
        rule['source_ids'] = sorted(rule['source_metadata'])
        for source, trees in rule['source_trees'].items():
            rule['source_trees'][source] = sorted(trees)
        if rule['deps']:
            rule['rule_type'] = 'REGULAR_DEPENDENCY'
        else:
            rule['rule_type'] = 'INDEPENDENT'
            rule['self_set'] = rule['target']
    return rules


def discover_observations(rows, task, frozen, registry, syntax_by_index, *, mwes_by_index=None, provenance=None,
               debug_output=None, allow_multi_intent=False, global_concepts=None,
               _executor=None, workers=1, progress=None):
    """Collect each labelled SV once per tree, independent of its Concept routes."""
    from nlp_module.NLP_stanza_toolkit import POS_EXTRACTION_PROTOCOL
    schema = frozen
    mwes_by_index = mwes_by_index or {}
    frame_pool = FrozenFramePool()
    all_obs, audits = [], []
    eligible_rows, excluded_rows = [], []
    if progress:
        progress(dict(stage='task_source_prepare', channel='CAT',
            processed=0, total=len(rows), workers=workers))
    for number, (row, result) in enumerate(_preparation_rows(rows, syntax_by_index, schema,
            registry, mwes_by_index, frame_pool, _executor, workers), 1):
        observations, audit, excluded = result
        all_obs.extend(observations)
        audits.append(audit)
        if excluded is None:
            eligible_rows.append(row)
        else:
            excluded_rows.append(excluded)
        if progress and (number == 1 or number % 25 == 0 or number == len(rows)):
            progress(dict(stage='task_source_prepare', channel='CAT',
                processed=number, total=len(rows), workers=workers))
    meta = dict(provenance or {})
    meta['global_concepts_sha256'] = global_concepts['sha256']
    if 'training_syntax_file' in global_concepts:
        meta['training_syntax_file'] = global_concepts['training_syntax_file']
    meta['concept_scope'] = 'all_training_frozen'
    meta['recognition_channel'] = 'CAT'
    meta['pos_extraction_protocol'] = POS_EXTRACTION_PROTOCOL
    meta['sf_structure_protocol'] = STRUCTURE_PROTOCOL
    meta['dependency_representation'] = 'basic_monotonic_paths_and_siblings_one_feature_per_hop'
    meta['dependency_generation_protocol'] = GENERATION_PROTOCOL
    meta['mwe_policy'] = 'sf-whole-mwe-cover-v1'
    from learning_stage.MWE_detection import EXTRACTION_PROTOCOL
    meta['mwe_extraction_protocol'] = EXTRACTION_PROTOCOL
    meta['max_sf_condition_count'] = MAX_GENERATION_DEPTH
    meta['multi_intent_policy'] = ('utterance_in_each_original_intent_task; unchanged_global_slots'
                                 if allow_multi_intent else 'single_intent_only')
    debug = dict(protocol='kal2-sf-preparation-debug-v1', task=task,
        input_sentence_count=len(rows), rso_sentence_count=len(eligible_rows),
        rso_observation_count=len(all_obs), excluded_sentence_count=len(excluded_rows),
        excluded_from_rso=excluded_rows)
    meta.update(preparation='kal2-raw-sf-v1', raw_training_sha256=digest(rows),
        knowledge_sha256=digest(schema), mwe_sha256=digest(mwes_by_index), tree_audit=audits,
        no_admitted_tree_policy='debug_only_excluded_from_rso', sf_preparation_debug=debug)
    if debug_output is not None:
        debug_output(deepcopy(debug))
    del frame_pool
    # The frames are already packed. Only detach caller-owned metadata and rows.
    return dict(protocol=PREPARED_PROTOCOL, task=task, observations=all_obs,
                schema=deepcopy(schema), training_rows=deepcopy(eligible_rows),
                lexicon=None, expansion=None, provenance=deepcopy(meta))


def _preparation_rows(rows, syntax, schema, registry, mwes, frame_pool, executor, workers):
    if executor is None:
        for row in rows:
            i = row['dataset_index']
            yield row, _prepare_sf_row(row, syntax[i], schema, registry, mwes.get(i, {}), frame_pool)
        return
    from collections import deque
    from itertools import islice
    from nlp_module.NLP_entry import IndexedSentenceData
    indexed = isinstance(syntax, IndexedSentenceData)
    pending, source = deque(), iter(rows)
    def submit():
        batch = list(islice(source, 8))
        if not batch:
            return
        jobs = []
        for row in batch:
            i = row['dataset_index']
            jobs.append((row, syntax.entries[i] if indexed else syntax[i], mwes.get(i, {})))
        pending.append((batch, executor.submit(_preparation_worker, jobs, indexed)))
    # Do not submit the entire Task: completed Future objects retain results.
    for _ in range(min(len(rows), 2*workers)):
        submit()
    try:
        while pending:
            batch, future = pending.popleft()
            result = future.result()
            submit()
            yield from zip(batch, result, strict=True)
            del result, future
    finally:
        for _, future in pending:
            future.cancel()


def _prepare_sf_row(row, syntax, schema, registry, mwes_by_tree, frame_pool):
    """Sentence-local Cat paths; shared by serial and spawned execution."""
    from learning_stage.concept_identification import align_hsa_sets_to_tree
    idx, text = row['dataset_index'], row['text']
    trees, hsa, stats = admitted_trees(row, syntax, registry=registry)
    if any(u['type'] in ('complex', 'atomic') for u in hsa):
        raise ValueError('Complex-parent NE preparation is retired')
    pending = [u for u in hsa if u['type'] == 'pending']
    if pending:
        raise ValueError(f'Unresolved HSA annotations in training row {idx}; inspect global pending report')
    if not trees:
        excluded = dict(deepcopy(row), reason='no_admitted_tree',
            participates_in_rso=False, syntax_sha256=digest(syntax),
            candidate_tree_ids=[t['tree_id'] for t in syntax['trees']],
            raw_tree_count=len(syntax['trees']), filter_stats=deepcopy(stats))
        audit = dict(dataset_index=idx, syntax_sha256=digest(syntax),
            raw_tree_count=len(syntax['trees']), admitted_tree_ids=[],
            filter_stats=stats, frameless_annotation_ids=[],
            excluded_annotation_ids=[f'SF:{idx}:{j}' for j in range(len(row['entities']))],
            status='no_admitted_tree')
        return [], audit, excluded
    parts = []
    for tree in trees:
        aligned = align_hsa_sets_to_tree(text, hsa, tree['node'])
        if aligned is None:
            raise ValueError('HSA admitted a tree that cannot be aligned')
        if any(u['few_shot_name'] not in schema for u in aligned):
            raise ValueError('Missing knowledge for HSA Set')
        mwes = mwes_by_tree.get(tree['tree_id'], [])
        for m in mwes:
            ids = m.get('indices')
            if (not isinstance(ids, list) or not ids or ids != sorted(set(ids))
                    or any(type(i) is not int or not 0 <= i < len(tree['pos']) for i in ids)):
                raise ValueError('Invalid tree-local MWE indices')
        from learning_stage.MWE_detection import selected_mwes
        # These occurrences were frozen before DA. Do not discover new
        # MWE occurrences from regenerated syntax during DD.
        mwes = selected_mwes(mwes)
        generated = extract_tree(text, idx, row['entities'], aligned, labeled_basic_edges(tree),
            tree['spans'], tree_id=tree['tree_id'], pos=tree['pos'], mwes=mwes, basic_edges=tree['edges'])
        # Reuse equal geometry within the row before packing its stats.
        for observation in generated:
            observation['frames'] = [frame_pool(f) for f in observation['frames']]
        parts.extend(generated)
    present = {o.get('annotation_source_id', o['observation_id']) for o in parts}
    missing = []
    for j, a in enumerate(row['entities']):
        sid = f'SF:{idx}:{j}'
        if sid not in present:
            missing.append(sid)
            parts.append(dict(observation_id=sid, target=a['entity'], target_kind='regular',
                dataset_index=idx, sentence=text, char_span=[a['start'], a['end']],
                surface=text[a['start']:a['end']], instance='', frames=[], **identity(a['entity'])))
    observations = merge_observations(parts)
    for observation in observations:
        observation['frames'] = PackedAudit(observation['frames'])
    audit = dict(dataset_index=idx, syntax_sha256=digest(syntax),
        raw_tree_count=len(syntax['trees']), admitted_tree_ids=[t['tree_id'] for t in trees],
        filter_stats=stats, frameless_annotation_ids=missing,
        mwe_covered_annotation_ids=sorted({o.get('annotation_source_id', o['observation_id'])
            for o in parts if o.get('mwe_covered_center') and not o['frames']}),
        status='prepared')
    return observations, audit, None


def _init_preparation_worker(schema, registry):
    """One read-only context per process; sentence stats never lives here."""
    global _PREPARATION_CONTEXT
    _PREPARATION_CONTEXT = (frozenset(schema), registry)


def _preparation_worker(jobs, indexed):
    from nlp_module.NLP_entry import IndexedSentenceData
    labels, registry = _PREPARATION_CONTEXT
    frames = FrozenFramePool()
    results = []
    for row, syntax, mwes in jobs:
        if indexed:
            i = row['dataset_index']
            syntax = IndexedSentenceData({i: syntax})[i]
        results.append(_prepare_sf_row(row, syntax, labels, registry, mwes, frames))
    return results


def admitted_trees(row, syntax, *, registry=None):
    """Use the frozen DA tree pool; do not re-filter it during Task preparation."""
    from nlp_module.NLP_stanza_toolkit import (
        syntax_token_records as token_records,
        validate_sentence_syntax,
    )
    from learning_stage.concept_identification import analyze_hierarchical_structure
    validate_sentence_syntax(row['text'], syntax)
    trees = syntax['trees']
    if not trees:
        return [], [], dict(n_total=0, n_admitted=0, df_applied=False)
    tokens = token_records(row['text'], trees[0])
    hsa = analyze_hierarchical_structure(row['text'], row['entities'],
                                         token_analysis={'token_records': tokens}, registry=registry)
    return trees, hsa, dict(n_total=len(trees), n_admitted=len(trees), df_applied=False)


def extract_tree(sentence, dataset_index, annotations, aligned, edges,
                 spans, *, tree_id, pos, mwes=(), basic_edges=None):
    """SET denotes a Cat: the full label, never an NE type or a word-list route."""
    from learning_stage.MWE_detection import selected_mwes

    mwes = selected_mwes(mwes)
    words = surface_tokens(sentence, spans)
    units = [u for u in aligned if u['type'] == 'set']
    parents, children = rule_adjacency(edges, words, pos)
    governors = basic_governors(edges if basic_edges is None else basic_edges, len(spans))
    # Use the gold BIO to distinguish a labelled endpoint from a literal WORD.
    # MWE stats on that path remains an independent alternative.
    endpoints = {(tuple(sorted(u['indices'])), u['few_shot_name']) for u in units}
    indexed_endpoints = endpoint_index(
        [dict(kind='SET', value=label, indices=ids) for ids, label in sorted(endpoints)], governors)
    annotations_by_span = defaultdict(list)
    for index, annotation in enumerate(annotations):
        annotations_by_span[annotation['start'], annotation['end'], annotation['entity']].append(index)

    geometries, observations = {}, []
    for unit in units:
        name, ids = unit['few_shot_name'], tuple(sorted(unit['indices']))
        covered = not allows_span(ids, mwes)
        if not covered and ids not in geometries:
            geometries[ids] = geometry(ids, parents, children, words, governors=governors,
                                      pos=pos, mwes=mwes, with_lexicon=True, concepts=indexed_endpoints)
        start, end = min(spans[i][0] for i in ids), max(spans[i][1] for i in ids)
        sources = annotations_by_span.get((start, end, name), [])
        if not sources:
            raise ValueError(('Set span has no original annotation', dataset_index, [start, end], name))
        metadata = {k: unit[k] for k in ('structure_protocol', 'structure_kind', 'set_name', 'concept_name', 'full_sn') if k in unit}
        frames = []
        if not covered:
            structure = geometries[ids]
            frames = [dict(base=center_base(name), deps=structure['deps'], trees=[tree_id],
                           atom_lexicon=structure['atom_lexicon'], paths=structure['paths'],
                           center_lemma=' '.join(words[i] for i in ids))]
        for index in sources:
            source = f'SF:{dataset_index}:{index}'
            observations.append(dict(observation_id=source, annotation_source_id=source,
                target=name, target_kind='regular', **metadata, dataset_index=dataset_index,
                sentence=sentence, char_span=[start, end], surface=sentence[start:end],
                mwe_surfaces=sorted({m['lemma'] for m in mwes}), instance='', frames=frames,
                **(dict(mwe_covered_center=True, mwe_covered_tree_ids=[tree_id]) if covered else {})))
    return observations


def merge_observations(rows):
    obs = {}
    for row in rows:
        s = row['observation_id']
        if s not in obs:
            obs[s] = {**row, 'frames': []}
        if any(obs[s][f] != row[f] for f in ('target', 'target_kind', 'instance', 'char_span')):
            raise ValueError('Source identity drift between trees')
        # Keep tree-local frames; never manufacture joint cross-tree stats.
        obs[s]['frames'].extend(row['frames'])
        if 'mwe_surfaces' in row:
            obs[s]['mwe_surfaces'] = sorted(set(obs[s].get('mwe_surfaces', [])) | set(row['mwe_surfaces']))
        if row.get('mwe_covered_center'):
            obs[s]['mwe_covered_center'] = True
            obs[s]['mwe_covered_tree_ids'] = sorted(set(obs[s].get('mwe_covered_tree_ids', []))
                                                    | set(row['mwe_covered_tree_ids']))
    return [obs[s] for s in sorted(obs)]


# 中心词与实际依存路径：R、S、Request 共用

def span_head(ids, governors):
    if len(ids) == 1:
        return next(iter(ids))
    inside = ids if isinstance(ids, (set, frozenset)) else frozenset(ids)
    head = None
    for token in inside:
        parent = governors[token]
        if parent == -2:
            return None
        if parent not in inside:
            if head is not None:
                return None  # Disconnected BIO on this tree; do not guess.
            head = token
    return head


def basic_governors(edges, size):
    """The Basic tree supplies both heads and dependency paths."""
    result = [-1] * size  # The sentence root has no governor.
    for parent, child, *_ in edges:
        if result[child] in (-1, parent):
            result[child] = parent
        else:
            result[child] = -2  # An ambiguous standalone fixture is not a tree.
    return tuple(result)


def concept_endpoint(feature, info):
    """Name a Concept endpoint from R's labelled ROC or a request's observed feature."""
    kind, value = feature['kind'], feature['value']
    if kind == 'NER' and value not in ('', '?', 'O', 'UNKNOWN'):
        from learning_stage.concept_identification import OCCURRENCE_FEATURE_POLICY
        if ('ner_values' in info and value not in info['ner_values']
                and info.get('recognition_policy') != OCCURRENCE_FEATURE_POLICY):
            return None
        return concept_id(feature)
    if kind == 'CON' and info.get('concept_route'):
        if info['concept_route'] in ('MAX','EXT','NE+MAX','NE+EXT'):
            prefix, sep, name = value.partition(':')
            if sep:
                return value if value == lexical_id(info, name) else None
            return lexical_id(info, value)
        return None
    if (kind == 'CON' and info.get('concept_route') != 'EXT'
            and info.get('set_class') not in ('FULLY_OBTAINABLE', 'FINITE_EXTENDABLE')):
        return 'MCAT:' + value


def concept_nodes(occurrences):
    """One small node per (token span, observable NE/MAX), shared by all centres."""
    unique = {(tuple(ids), value) for ids, value in occurrences if value is not None}
    return [dict(kind='CON', value=v, indices=ids, feature=dict(kind='CON', value=v))
            for ids, v in sorted(unique)]


def endpoint_index(endpoints, governors):
    by_token = defaultdict(list)
    for eid, node in enumerate(endpoints):
        if node['kind'] == 'MWE':
            head = span_head(node['indices'], governors)
            if head is not None:
                by_token[head].append((eid, node))
            continue
        if node['kind'] in ('CON', 'SET'):
            # Retain membership for WORD suppression, not as dependency hits.
            node = dict(node, head=span_head(node['indices'], governors))
        if node['kind'] in ('CON', 'SET', 'WORD'):
            for token in node['indices']:
                by_token[token].append((eid, node))
    return by_token


def mwe_path_index(mwes, governors):
    """Return admissible MWEs, their endpoints, and tokens that cannot be intermediate heads."""
    active, endpoints, nonheads = [], defaultdict(list), set()
    for mwe in mwes:
        head = span_head(mwe['indices'], governors)
        active.append(mwe)
        if head is not None:
            endpoints[head].append(mwe)
        nonheads.update(i for i in mwe['indices'] if i != head)
    return active, endpoints, nonheads


def lexical_nodes(index, words, mwes):
    """Covered tokens expose their whole MWE only, not a component WORD."""
    covering = [m for m in mwes if index in m['indices']]
    if covering:
        return [dict(kind='MWE', value=m['lemma']) for m in covering]
    return [dict(kind='WORD', value=words[index])]


def relation_metadata(direction, path, words, mwes):
    """Every two-hop path embeds its actual same-tree lexical middle node."""
    if direction not in ('sibling', 'path'):
        return {}
    if len(path) != 3:
        raise ValueError('A two-hop path requires exactly one intermediate node')
    parents = lexical_nodes(path[1], words, mwes)
    if len(parents) != 1:
        raise ValueError('Two-hop intermediate requires one whole lexical node')
    return {'parent' if direction == 'sibling' else 'via': parents[0]}


def whole_relations(*args, pos, mwes=(), **kwargs):
    """An internal MWE edge cannot become another rule dependency hop."""
    if not isinstance(pos, (list, tuple)) or not pos:
        raise ValueError('Feature generation requires the actual candidate token POS')
    covers = [set(m['indices']) for m in mwes]
    return [row for row in feature_relations(*args, pos=pos, **kwargs)
            if not any(a in cover and b in cover for a, b in zip(row[2], row[2][1:])
                       for cover in covers)]


def lexical_paths(bound, parents, children, words, *, governors, pos, mwes, endpoints=None,
                  indexed_endpoints=None, concepts=None):
    """Yield (named atom, real token path, optional endpoint ID), lazily.

    Explicit endpoints retain their exact candidate IDs/order.
    The centre and each whole-phrase feature touch the outside only at their
    Basic head.
    A Concept covers its tokens in R, S and Requests: no extra WORD endpoint.
    MWE and CON remain independent alternatives on the same physical path.
    """
    bound = frozenset(bound)
    start = span_head(bound, governors)
    if start is None:
        return
    by_token = None
    if endpoints is not None:
        by_token = indexed_endpoints
        if by_token is None:
            by_token = endpoint_index(endpoints, governors)
    mwes, mwe_ends, mwe_nonheads = mwe_path_index(mwes, governors)
    for direction, relation, path in whole_relations((start,), bound, parents, children,
            max_depth=MAX_GENERATION_DEPTH,
            pos=pos, mwes=mwes):
        # relation_metadata represents a covered middle token by its whole MWE.
        if len(path) == 3 and path[1] in mwe_nonheads:
            continue
        last = path[-1]
        covered_by_concept = False
        choices = []
        if endpoints is None:
            choices.append((None, 'WORD', words[last], (last,)))
            choices.extend((None, 'MWE', m['lemma'], m['indices']) for m in mwe_ends.get(last, ()))
            nodes = concepts.get(last, ()) if concepts else ()
        else:
            nodes = by_token.get(last, ())
        for eid, node in nodes:
            kind, ids = node['kind'], node['indices']
            if kind in ('CON', 'SET'):
                if not bound.isdisjoint(ids):
                    continue
                covered_by_concept = True
                if last != node['head'] or (len(path) == 3 and path[1] in ids):
                    continue
            choices.append((eid if endpoints is not None else None,kind,node['value'],ids))
        seen_con = set() if covered_by_concept and endpoints is None else None
        metadata = relation_metadata(direction, path, words, mwes)
        for eid, kind, value, indices in choices:
            if ((kind == 'WORD' and (covered_by_concept or not allows_span(indices, mwes)))
                    or not bound.isdisjoint(indices)
                    or (kind == 'MWE' and len(path) == 3 and path[1] in indices)):
                continue
            if seen_con is not None and kind in ('CON', 'SET'):
                if value in seen_con:
                    continue  # Overlapping analyses of one end token are one physical witness.
                seen_con.add(value)
            yield named_atom(direction, relation, kind, value, **metadata), list(path), eid


def geometry(bound, parents, children, words, *, governors, pos, mwes, with_lexicon=False,
             unique_paths=False, concepts=None):
    """One dependency/path bank, independent of all centre type alternatives.

    Retain original path multiplicity for archived R equivalence; blind edge
    adapters may deduplicate their path lists as before. DD still deduplicates
    actual bound occurrences, not merely dependency strings.
    """
    paths, lexicon = defaultdict(list), defaultdict(set)
    for atom, path, _ in lexical_paths(bound, parents, children, words,
                                      governors=governors, pos=pos, mwes=mwes, concepts=concepts):
        raw = key(atom)
        if not unique_paths or path not in paths[raw]:
            paths[raw].append(path)
        if with_lexicon:
            lexicon[raw].add(key(dict(atom, kind='LEX' if atom['kind']=='WORD' else atom['kind'])))
    result = dict(deps=sorted(paths), paths=dict(paths))
    if with_lexicon:
        result['atom_lexicon'] = {raw:sorted(values) for raw,values in lexicon.items()}
    return result


def adjacency(edges, token_count=None, *, exclude_for_rules=None):
    """Index validated dependency edges; by default keep the entire syntax graph."""
    parents, children = defaultdict(set), defaultdict(set)
    seen = set()
    for edge in edges:
        if (not isinstance(edge, (list, tuple)) or len(edge) != 3
                or any(type(i) is not int or i < 0 for i in edge[:2])
                or edge[0] == edge[1]
                or (token_count is not None and any(i >= token_count for i in edge[:2]))
                or not valid_relation('child', 1, relation=edge[2])):
            raise ValueError('SF requires labelled dependency edges [head, child, relation]; rebuild syntax')
        p, c, relation = edge
        identity = (p, c, relation)
        if identity in seen:
            raise ValueError('Repeated dependency edge')
        seen.add(identity)
        if exclude_for_rules is not None and (relation.partition(':')[0] == 'punct'
                or p in exclude_for_rules or c in exclude_for_rules):
            continue
        parents[c].add((p, relation))
        children[p].add((c, relation))
    return parents, children


def rule_adjacency(edges, words=None, pos=None):
    """The rule graph omits punctuation and standalone 'of'; syntax validation still uses the full graph."""
    excluded = {i for i, word in enumerate(words or ()) if word.casefold() == 'of' or _punct_surface(word)}
    excluded.update(i for i, tag in enumerate(pos or ())
                 if tag in {'PUNCT', '.', ',', ':', '``', "''", '-LRB-', '-RRB-', 'HYPH', 'NFP'})
    tokens = words if words is not None else pos
    n = len(tokens) if tokens is not None else None
    return adjacency(edges, n, exclude_for_rules=excluded)


def root_relations(starts, boundary, parents, children, max_depth=MAX_GENERATION_DEPTH, *, pos=None):
    """Enumerate parent-only and child-only paths.

    Never revisit a token or re-enter the centre span. Parallel named edges
    stay distinct. Never change direction to reach a sibling or shared child.
    """
    if type(max_depth) is not int or not 1 <= max_depth <= MAX_GENERATION_DEPTH:
        raise ValueError(f'SF generated path length must be in 1..{MAX_GENERATION_DEPTH}')
    result = set()
    for direction, neighbours in (('parent', parents), ('child', children)):
        frontier = [(start, (), (start,)) for start in sorted(starts)]
        for depth in range(1, max_depth + 1):
            following = []
            for current, steps, tokens in frontier:
                for endpoint, relation in sorted(neighbours.get(current, ())):
                    if endpoint in boundary or endpoint in tokens:
                        continue
                    new_steps, new_tokens = steps + ((direction, relation),), tokens + (endpoint,)
                    result.add((direction if depth == 1 else 'path',
                                relation if depth == 1 else new_steps, new_tokens))
                    following.append((endpoint, new_steps, new_tokens))
            frontier = following
    return sorted(result)


def feature_relations(starts, boundary, parents, children, max_depth=MAX_GENERATION_DEPTH, *, pos=None):
    """Monotonic paths plus siblings bound through one actual common parent."""
    result = set(root_relations(starts, boundary, parents, children, max_depth, pos=pos))
    if max_depth == 1:
        return sorted(result)  # Do not enumerate physical two-hop siblings.
    for start in sorted(starts):
        for parent, first in sorted(parents.get(start, ())):
            if parent in boundary:
                continue
            for endpoint, second in sorted(children.get(parent, ())):
                if endpoint in boundary or endpoint == parent:
                    continue
                result.add(('sibling', (first, second), (start, parent, endpoint)))
    return sorted(result)


# 依存条件、组合约束与规则记录

def _relation_name(relation):
    return (isinstance(relation, str) and bool(relation) and relation != 'root'
            and not any(c.isspace() for c in relation))


def valid_relation(direction, depth, *, relation=None):
    if type(depth) is not int:
        return False
    if depth == 1:
        return direction in ('parent', 'child') and _relation_name(relation)
    if direction == 'sibling':
        return (depth == 2 and isinstance(relation, (list, tuple)) and len(relation) == 2
                and all(_relation_name(name) for name in relation))
    return (direction == 'path' and depth == 2
            and isinstance(relation, (list, tuple)) and len(relation) == depth
            and all(isinstance(step, (list, tuple)) and len(step) == 2
                    and step[0] in ('parent', 'child') and _relation_name(step[1])
                    for step in relation)
            and all(step[0] == relation[0][0] for step in relation))


def named_atom(direction, relation, kind, value, *, parent=None, via=None):
    atom = dict(direction=direction, depth=len(relation) if direction in ('path', 'sibling') else 1,
                relation=relation, kind=kind, value=value)
    if direction == 'sibling':
        if not valid_parent(parent):
            raise ValueError('Sibling path requires its common parent WORD/MWE')
        atom['parent'] = dict(parent)
    elif parent is not None:
        raise ValueError('Common parent metadata belongs only to a sibling path')
    if direction == 'path':
        if not valid_parent(via):
            raise ValueError('Two-hop path requires its actual intermediate WORD/MWE')
        atom['via'] = dict(via)
    elif via is not None:
        raise ValueError('Intermediate metadata belongs only to a two-hop path')
    return atom


def valid_parent(parent):
    return (isinstance(parent, dict) and set(parent) == {'kind', 'value'}
            and parent['kind'] in ('WORD', 'MWE')
            and isinstance(parent['value'], str) and bool(parent['value']))


def valid_endpoint(atom):
    kind, value = atom.get('kind'), atom.get('value')
    if not isinstance(value, str) or not value:
        return False
    if kind == 'CON':
        route, _, name = value.partition(':')
        return route in ('NE', 'MCAT', 'ECAT') and bool(name) and name not in ('?', 'UNKNOWN', 'O')
    return kind in ('WORD', 'MWE', 'SET')


def valid_atom_relation(atom):
    return (valid_relation(atom.get('direction'), atom.get('depth'),
                           relation=atom.get('relation'))
            and (valid_parent(atom.get('parent')) if atom.get('direction') == 'sibling'
                 else 'parent' not in atom)
            and (valid_parent(atom.get('via')) if atom.get('direction') == 'path'
                 else 'via' not in atom))


def _parsed_atoms(raw):
    parsed = {value:json.loads(value) for value in raw}
    if len(parsed) != len(raw):
        raise ValueError('Repeated dependency atom')
    for atom in parsed.values():
        allowed = {'direction', 'depth', 'relation', 'kind', 'value'}
        if atom.get('direction') == 'sibling':
            allowed.add('parent')
        if atom.get('direction') == 'path':
            allowed.add('via')
        if (set(atom) != allowed or
                not valid_atom_relation(atom) or
                not valid_endpoint(atom)):
            raise ValueError('Invalid named dependency path atom')
    return parsed


def validate_atoms(raw):
    return {key(atom) for atom in _parsed_atoms(raw).values()}


@lru_cache(maxsize=8192)
def _punct_surface(text):
    # Test the whole token, not whether a name happens to contain a period or hyphen.
    return bool(text.strip()) and all(c.isspace() or c == '`' or unicodedata.category(c)[0] == 'P'
                                     for c in text)


def complete_pattern(deps):
    """The centre may have one named path, not two independent dependencies."""
    if not deps:
        return True  # Independent rules have a centre but no dependency edges.
    if len(deps) != 1:
        return False
    atom = json.loads(next(iter(deps)))
    return valid_atom_relation(atom) and valid_endpoint(atom)


def same_path(deps, paths):
    """Both hops must belong to the same three distinct tokens."""
    if len(deps) > 1:
        return False
    for raw in deps:
        if json.loads(raw)['depth'] == 2:
            if raw not in paths:
                raise ValueError('Two-hop path requires saved token paths')
            return any(len(path) == 3 and len(set(path)) == 3
                       and all(type(i) is int and i >= 0 for i in path) for path in paths[raw])
    return True


def bound_path_occurrences(deps, paths):
    """Count each physical path once, even when repeated in the same tree."""
    raw, = deps
    if raw not in paths:
        raise ValueError('DD occurrence counting requires saved token paths')
    depth = json.loads(raw)['depth']
    seen = set()
    for path in paths[raw]:
        if (len(path) != depth + 1 or len(set(path)) != len(path)
                or any(type(i) is not int or i < 0 for i in path)):
            raise ValueError('Invalid physical DD token path')
        tokens = tuple(path)
        if tokens not in seen:
            seen.add(tokens)
            yield (tokens,)


def _rule_dep_allowed(atom):
    """Apply the existing relation cut-offs to one complete path."""
    relation = atom['relation']
    if atom['direction'] == 'path':
        steps = relation
    elif atom['direction'] == 'sibling':
        steps = zip(('parent', 'child'), relation)
    else:
        steps = ((atom['direction'], relation),)
    if any(f['kind'] in ('WORD', 'MWE') and _punct_surface(f['value'])
           for f in (atom, atom.get('via'), atom.get('parent')) if f):
        return False
    for index, (direction, name) in enumerate(steps):
        relation = name.partition(':')[0]
        if relation in ('det', 'punct'):
            return False
        if atom['depth'] == 2 and (relation == 'obj' or
                (index == 0 and direction == 'child' and relation == 'case')):
            return False
    return True


def dependency_patterns(frame, condition_count=None, *, for_rules=False):
    """One complete path per R, with one feature for each edge on it."""
    if condition_count == 0:
        return
    paths = frame.get('paths', frame.get('dependency_paths', {}))
    for raw, atom in sorted(_parsed_atoms(frame['deps']).items()):
        if condition_count is not None and atom['depth'] != condition_count:
            continue
        if for_rules and not _rule_dep_allowed(atom):
            continue
        if atom['depth'] == 1 or same_path((raw,), paths):
            yield (raw,)


def rid(base, deps, target, kind, conclusion_mode=None):
    return 'CA4:' + hashlib.sha256(key([kind, base, sorted(deps), target, conclusion_mode]).encode()).hexdigest()[:24]


def center_base(label, kind='regular', feature=None):
    base = dict(kind='SET', value=label, complex='')
    if feature is not None:
        base['feature'] = deepcopy(feature)
    return base


def iter_frame_variants(frame):
    """Yield exact legacy typed views without copying paths/dependencies."""
    if 'center_features' not in frame:
        yield frame
        return
    structure = {k: v for k, v in frame.items()
                 if k not in ('center_features', 'bind_center_feature')}
    for feature in frame['center_features']:
        view = dict(structure)
        if feature is not None:
            view['observed_feature'] = feature
            if frame['bind_center_feature']:
                view['base'] = dict(structure['base'], feature=feature)
        yield view


def iter_observation_frames(observation):
    for frame in observation['frames']:
        yield from iter_frame_variants(frame)


@lru_cache(maxsize=32768)
def conservative_probability(u, d):
    """Smoothed positive share minus 1.65 posterior standard deviations (before normalization)."""
    if not isfinite(u + d) or u < 0 or d < 0 or u + d == 0:
        raise ValueError('DD probability needs nonnegative weighted counts and stats')
    a, b = u + 1, d + 1
    total = a + b
    value = a / total - 1.65 * sqrt(a * b / (total**2 * (total + 1)))
    return Fraction(str(value))


def normalize_rule_score(raw, lower, upper):
    """Keep tied candidates when this task has no score spread."""
    return (raw - lower) / (upper - lower) if upper != lower else Fraction(1)


@lru_cache(maxsize=16384)
def _depth_signature(outcome):
    # Endpoint order is canonical. A(1),B(2) is not A(2),B(1).
    return '/'.join(str(atom['depth']) for atom in json.loads(outcome))


def empty_family():
    # Per outcome: [actual paths, supporting units]. Per shape: [all paths, eligible units].
    return {'outcomes': {}, 'totals': {}}


def _add_counts(table, item, paths, units):
    row = table.setdefault(item, [0,0])
    row[0] += paths
    row[1] += units


def add_tree(family, counts, weight):
    """Each distinct physical path contributes its tree's normalized weight."""
    totals = Counter()
    for o,n in counts.items():
        totals[_depth_signature(o)] += n
    for shape, n in totals.items():
        _add_counts(family['totals'], shape, n * weight, 1)
    for o, n in counts.items():
        _add_counts(family['outcomes'], o, n * weight, 1)


def _add_family(dst, src, *, one_sentence=False):
    for field in ('totals', 'outcomes'):
        for item,(paths,units) in src[field].items():
            _add_counts(dst[field],item,paths,1 if one_sentence else units)


def merge_task_counts(dst, src):
    for g,family in src.items():
        if g in dst:
            _add_family(dst[g],family)
        else:
            dst[g] = family


def semantic_pattern(frame, kind, deps):
    """X is the label (Cat); Y is a WORD, MWE or another label (Cat)."""
    base = frame.get('base', {})
    center = (frame.get('source_set') or frame.get('profile_name')
              or (base.get('value') if base.get('kind') == 'SET' else None))
    if not isinstance(center, str) or not center:
        raise ValueError('DD requires the complete source Set identity, not its Concept')
    validate_atoms(deps)
    return dict(kind=kind, base=dict(kind='SET', value=center), deps=sorted(deps))


def rule_pattern(rule):
    return semantic_pattern(dict(base=rule['base'], source_set=rule.get('source_set'),
                                 profile_name=rule.get('source_profile')),
                            rule['target_kind'], rule['deps'])


def dependency_endpoint(atom):
    """The intermediate word belongs to r, not to a second endpoint y."""
    return dict(kind=atom['kind'], value=atom['value'])


def distribution_key(pattern):
    """Fixed Set and lexical endpoints; outcomes retain the complete paths."""
    scope = 'root'
    if (pattern['base'].get('kind') != 'SET' or
            not isinstance(pattern['base'].get('value'), str) or not pattern['base']['value']):
        raise ValueError('DD centre must be a complete Set, not a Concept')
    if not complete_pattern(pattern['deps']):
        raise ValueError('DD multi-hop conditions must include their bound intermediate node')
    atoms = []
    for raw in pattern['deps']:
        atom = json.loads(raw)
        if not valid_atom_relation(atom):
            raise ValueError('DD requires the complete named path; rebuild old depth-only stats')
        if atom['kind'] not in ('SET', 'WORD', 'MWE'):
            raise ValueError('DD needs Cat endpoints before Concept expansion')
        endpoint = key(dependency_endpoint(atom))
        outcome = {k: atom[k] for k in ('depth', 'direction', 'relation', 'parent', 'via') if k in atom}
        atoms.append((endpoint, key(outcome)))
    atoms.sort()
    return key([scope, pattern['base'], [a for a, _ in atoms]]), key([json.loads(i) for _, i in atoms])


class DistributionBuilder:
    def __init__(self):
        self.witnesses = defaultdict(set)

    def add_frame(self, dataset_index, tree_ids, frame, kind, *, center_span=None):
        # Count the physical path once per observable endpoint and outcome.
        for deps in dependency_patterns(frame):
            projected = semantic_pattern(frame, kind, deps)
            group, outcome = distribution_key(projected)
            for paths in bound_path_occurrences(deps, frame.get('paths', frame.get('dependency_paths', {}))):
                if center_span is None:
                    raise ValueError('DD occurrence counting requires the actual centre text span')
                self.witnesses[group, outcome].update(
                    (dataset_index, t, tuple(center_span), (), paths) for t in tree_ids)

    def groups(self, weights_by_index):
        by_group = defaultdict(list)
        for (g,o), ws in self.witnesses.items():
            by_group[g].append((o,ws))
        groups = {}
        for g,entries in by_group.items():
            by_sentence = defaultdict(lambda:defaultdict(Counter))
            for o,ws in entries:
                for witness in ws:
                    by_sentence[witness[0]][witness[1]][o] += 1
            group = empty_family()
            for index, trees in by_sentence.items():
                sentence = empty_family()
                weights = weights_by_index[index]
                for tree_id in sorted(trees):
                    add_tree(sentence, trees[tree_id], weights[tree_id])
                _add_family(group,sentence,one_sentence=True)
            groups[g] = group
        return groups


def _training_counts(observations, weights_by_index):
    # Deduplicate within each tree before pooling the counts across sentences.
    by_sentence = defaultdict(list)
    for ob in observations:
        by_sentence[ob['dataset_index']].append(ob)
    groups = {}
    for index in sorted(by_sentence):
        builder = DistributionBuilder()
        for ob in by_sentence[index]:
            for frame in ob['frames']:
                enriched = dict(frame, source_set=ob.get('set_name', ob['target']))
                builder.add_frame(index, frame['trees'], enriched, ob['target_kind'],
                                  center_span=ob['char_span'])
        merge_task_counts(groups, builder.groups(weights_by_index))
        builder.witnesses.clear()
        del builder
    return groups


def training_distribution(observations, weights_by_index):
    """One Task-wide Cat distribution, shared by every ROC projection."""
    return dict(protocol=DD_PROBABILITY_PROTOCOL, origin='training_task', counting=COUNTING,
                groups=_training_counts(observations, weights_by_index),
                observations_sha256=digest([digest(observations), weights_by_index]))


def validate_distribution(table):
    static_value('validated_dd_distribution', (table,), (), lambda: _validate_distribution(table))
    return table


def _validate_distribution(table):
    # Previously published unscored Services remain usable for blind Reasoning.
    if (isinstance(table, dict) and table.get('origin') == 'unscored'
            and table.get('protocol') == 'same-depth-task-topk-weighted-paths-conservative-v30'
            and table.get('groups') == {}):
        return True
    if (not isinstance(table, dict) or table.get('protocol') != DD_PROBABILITY_PROTOCOL or
            not isinstance(table.get('groups'), dict)):
        raise ValueError('Missing/stale DD distribution; rebuild from original Task trees')
    for group, outcomes in table['groups'].items():
        scope, base, endpoints = json.loads(group)
        if (scope not in ('root', 'leaf') or base.get('kind') != 'SET'
                or not base.get('value') or not 1 <= len(endpoints) <= 2):
            raise ValueError('Stale DD Set/endpoint family; rebuild from original Task trees')
        for endpoint in endpoints:
            atom = json.loads(endpoint)
            if atom.get('kind') == 'CON' or not valid_endpoint(atom) or set(atom) != {'kind', 'value'}:
                raise ValueError('Invalid DD endpoint identity')
        if not outcomes.get('outcomes') or not outcomes.get('totals'):
            raise ValueError('Missing grouped DD paths; regenerate from original trees')
        audit = Counter()
        for o,(paths,support) in outcomes['outcomes'].items():
            shape = _depth_signature(o)
            if not (paths > 0 and 0 < support <= outcomes['totals'][shape][1]):
                raise ValueError('Invalid DD path support count')
            audit[shape] += paths
        if (audit.keys() != outcomes['totals'].keys() or
                any(not isclose(audit[s], n, rel_tol=1e-12) or units <= 0
                    for s, (n, units) in outcomes['totals'].items())):
            raise ValueError('Inconsistent DD totals for the hop family')
    return True


def rule_stats(pattern, table):
    """Count matching paths (u) and other paths of the same depth and endpoints (d)."""
    if not pattern['deps']:
        return dict(u=None, d=None, probability_kind=SELF_KIND, scope='self')
    group, outcome = distribution_key(pattern)
    outcomes = table['groups'].get(group)
    if not outcomes or outcome not in outcomes['outcomes']:
        raise ValueError('Generated DD rule has no Task witness')
    u, support = outcomes['outcomes'][outcome]
    total, eligible = outcomes['totals'][_depth_signature(outcome)]
    return dict(u=u, d=max(0.0, total - u), probability_kind=DD_PROBABILITY_PROTOCOL,
                unit='weighted_bound_path', support_unit='sentence',
                supporting_units=support, eligible_units=eligible,
                scope='task', group=group, outcome=outcome)


def score_rules(rules, table):
    """Fit one range to the task's dependency Cat rules before filtering or ROC expansion."""
    validate_distribution(table)
    records = {rid: rule_stats(rule_pattern(r), table) for rid, r in rules.items()}
    raw = {rid: conservative_probability(row['u'], row['d'])
           for rid, row in records.items() if row['u'] is not None}
    scores = dict.fromkeys(rules, Fraction(1))
    if raw:
        lower, upper = min(raw.values()), max(raw.values())
        for rid, value in raw.items():
            scores[rid] = normalize_rule_score(value, lower, upper)
    for rid, score in scores.items():
        records[rid]['fraction'] = str(score)
    return scores, records


class DependencyMetadata(NamedTuple):
    kind: str
    depth: int
    canonical: str


def _decode_dependency(raw):
    from knowledge_base.Services_read import key
    atom = json.loads(raw)
    # Only immutable scalar metadata leaves this helper. Structural validation
    # remains in the existing frame/rule validators, not in the cache.
    if (not isinstance(atom['kind'], str) or
            not valid_atom_relation(atom)):
        raise ValueError('Invalid dependency metadata')
    return DependencyMetadata(atom['kind'], atom['depth'], key(atom))


def dependency_metadata(raw):
    # Bound both entry count and individual key size. Unusually long atoms
    # retain the same result but bypass the process-local cache.
    return _cached_dependency(raw) if len(raw) <= 2048 else _decode_dependency(raw)


def sf_feature_count(deps):
    """The centre contributes zero. A single bound path contributes one feature per hop."""
    if not deps:
        return 0
    raw, = deps
    return dependency_metadata(raw if isinstance(raw, str) else json.dumps(raw)).depth


DD_PROBABILITY_PROTOCOL = 'same-depth-task-cat-topk-weighted-paths-conservative-v31'
SELF_KIND = 'self_dependency_fixed_prior_not_DD'
COUNTING = 'distinct-bound-paths-topk-softmax-sentence-support-v3'
_cached_dependency = lru_cache(maxsize=4096)(_decode_dependency)


def cat_features(schema):
    """The ROC, not a particular SV or its NER result, defines the R alternatives."""
    return {label: service_features(info, info.get('concept_name', label.rsplit('.', 1)[-1]))
            for label, info in schema.items()}


def concept_views(rule, features):
    """Project X and optional Y independently, keeping the whole directed path intact."""
    endpoints = [rule['deps']]
    if rule['deps']:
        raw, = rule['deps']
        atom = json.loads(raw)
        if atom['kind'] == 'SET':
            endpoints = [[key(dict(atom, kind='CON', value=concept_id(f)))]
                         for f in features[atom['value']]]
        elif atom['kind'] not in ('WORD', 'MWE'):
            raise ValueError('Already projected DD endpoint')
    for base, deps in product(features[rule['base']['value']], endpoints):
        view = dict(base=base, deps=deps)
        if rule.get('conclusion_mode') == ROOT_CONCLUSION and base['kind'] != 'CON':
            view['output_concepts'] = [rule['target'].rsplit('.', 1)[-1]]
        yield view


def generate_candidates(payload, minimum, prepared_sha, *, weights_by_index):
    """Count and gate each Cat rule once. Only surviving rules become Concept Services."""
    observations = payload['observations']
    cats = _generate_patterns(observations, payload['schema'])
    total = len(cats)
    table = training_distribution(observations, weights_by_index)
    scores, stats = score_rules(cats, table)
    for cat_id, score in scores.items():
        if score < minimum:
            del cats[cat_id]
        else:
            cats[cat_id].update(probability=stats[cat_id]['fraction'],
                                probability_stats=stats[cat_id])
    del scores, stats

    for rule in cats.values():
        rule['source_pattern'] = rule_pattern(rule)

    rules, recognition = {}, {}
    for phase, channel in enumerate(('NER', 'POS'), 1):
        schema = channel_schema(payload['schema'], channel)
        recognition[channel] = compile_sf_knowledge(schema, observations, payload['training_rows'],
            mwe_inventory=payload['provenance'].get('mwe_inventory'))
        features = cat_features(schema)
        if channel == 'POS' and not any(f['kind'] == 'POS' for fs in features.values() for f in fs):
            continue
        for cat_id, rule in cats.items():
            for view in concept_views(rule, features):
                if channel == 'POS' and not uses_pos(view):
                    continue
                # Two different Y labels may project to the same NE. Retain their
                # separate scores, source trees and providers for Model Checking.
                identity = rid(view['base'], view['deps'], cat_id, rule['target_kind'])
                name = f'S{phase}:{identity}'
                service = dict(rule, original_rule_id=cat_id, service_id=name,
                               recognition_channel=channel, antecedents=[view])
                service['source_base'] = service.pop('base')
                del service['deps']
                rules[name] = service

    provenance = dict(matching_protocol=PIPELINE_PROTOCOL, prepared_input_sha256=prepared_sha,
                      observations_sha256=table['observations_sha256'])
    return dict(rules=rules, recognition=recognition, distribution=table, provenance=provenance,
                cat_rule_count=total, below_R=total - len(cats))
