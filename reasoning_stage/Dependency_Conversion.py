"""(5) Dependency Conversion — generate Requests from Concepts and Universal Dependencies.

Requests contain antecedents only. Gold labels never enter blind views."""

from collections import defaultdict
from collections.abc import Mapping
from functools import lru_cache
from itertools import product
from knowledge_base.Services_read import digest, key
from learning_stage.dependency_discovery import complete_pattern, rule_adjacency, same_path
from learning_stage.dependency_discovery import (
    basic_governors,
    concept_endpoint,
    concept_nodes,
    endpoint_index,
)
from learning_stage.dependency_discovery import geometry
from learning_stage.concept_identification import concept_id, sf_candidate_blocks, sf_units, tree_roc_types
from nlp_module.NLP_stanza_toolkit import allows_span, surface_tokens
from nlp_module.universal_dependency import labeled_basic_edges
import json


def blind_question(item):
    # No dataset index, original question id, intent, entities or SF task.
    # Repeated text receives the same input even when its reference differs.
    from knowledge_base.Services_read import digest
    text = item['text']
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Exam sentence must be nonempty')
    return dict(question_key=digest(text), text=text)


def checked_span(span, text):
    if (not isinstance(span, list) or len(span) != 2 or any(type(i) is not int for i in span)
            or not 0 <= span[0] < span[1] <= len(text)):
        raise ValueError('Invalid character span')
    return tuple(span)


@lru_cache(maxsize=1024)
def _checked_query_shape(deps):
    # Immutable, bounded dependency strings only. Validate the same conditions
    # as query(), once per shape rather than again for every sentence tree.
    if not complete_pattern(deps):
        raise ValueError('Expected a single one-hop or two-hop dependency path')


@lru_cache(maxsize=1024)
def _binding_shape(deps):
    # None = invalid; otherwise only two-hop atoms require actual path checks.
    if not complete_pattern(deps):
        return None
    return tuple(d for d in deps if json.loads(d)['depth'] == 2)


def _check_query_shape(deps):
    if (len(deps) <= 1 and all(isinstance(d, str) for d in deps)
            and sum(map(len, deps)) <= 2048):
        _checked_query_shape(tuple(deps))
    else:
        _checked_query_shape.__wrapped__(deps)


class IntervalChoices:
    """A DAG path is exactly one maximal independent set of intervals."""
    def __init__(self, blocks):
        self.blocks = blocks
        self.order = sorted(range(len(blocks)), key=lambda i: (blocks[i]['indices'], i))
        spans = []
        for i in self.order:
            ids = blocks[i]['indices']
            if ids != list(range(ids[0], ids[-1]+1)):
                raise ValueError('Local projection requires contiguous candidate spans')
            spans.append((ids[0], ids[-1]+1))
        self.starts = [not any(b <= lo for a,b in spans) for lo,hi in spans]
        self.ends = [not any(a >= hi for a,b in spans) for lo,hi in spans]
        self.parents = [[i for i,(a,b) in enumerate(spans[:j]) if b <= lo
            and not any(x >= b and y <= lo for x,y in spans)] for j,(lo,hi) in enumerate(spans)]
        self.overlaps = [frozenset(j for j, other in enumerate(blocks)
            if i != j and set(block['indices']).intersection(other['indices']))
            for i, block in enumerate(blocks)]

    def witness(self, required=(), excluded=()):
        """Find one maximal path satisfying the constraints, or None.

        Excluded nodes stay in the DAG's maximality constraints: removing
        them before constructing the DAG could invent a non-maximal choice.
        Excluding every competitor overlapping a required node forces that
        node onto every remaining maximal path. One prefix per DAG node is
        therefore enough; no combinations of prefix paths are materialized.
        """
        required, excluded = frozenset(required), frozenset(excluded)
        if required & excluded:
            return None
        if not (required | excluded) <= set(range(len(self.blocks))):
            raise ValueError('Unknown interval constraint')
        if not self.blocks:
            return ()
        for i in required:
            if self.overlaps[i] & required:
                return None
            excluded = excluded | self.overlaps[i]
        paths = []
        for j, original in enumerate(self.order):
            path = None
            if original not in excluded:
                if self.starts[j]:
                    path = (original,)
                else:
                    for i in self.parents[j]:
                        if paths[i] is not None:
                            path = paths[i] + (original,)
                            break
            paths.append(path)
            if self.ends[j] and path is not None:
                return path
        return None


class _Fields(Mapping):
    """Private tuple-backed row with a shared layout (not a public JSON view)."""
    __slots__ = ('layout', '_values')

    def __init__(self, layout, values):
        self.layout, self._values = layout, tuple(values)

    def __getitem__(self, name):
        try:
            return self._values[self.layout.index(name)]
        except ValueError:
            raise KeyError(name) from None

    def __iter__(self):
        return iter(self.layout)

    def __len__(self):
        return len(self.layout)

    def __retained_children__(self):
        return self.layout, self._values


class _Candidate(Mapping):
    """One typed alternative references shared position/Concept material."""
    __slots__ = ('identity', 'feature', 'core')

    def __init__(self, identity, feature, core):
        self.identity, self.feature, self.core = identity, feature, core

    def __getitem__(self, name):
        if name == 'id': return self.identity
        if name == 'feature': return self.feature
        return self.core[name]

    def __iter__(self):
        yield 'id'
        yield from self.core
        yield 'feature'

    def __len__(self):
        return len(self.core) + 2

    def __retained_children__(self):
        return self.identity, self.feature, self.core


_SLOT_FIELDS = ('kind', 'indices', 'alternatives')
_ALTERNATIVE_FIELDS = ('slot', 'unit', 'feature')


class SObservationTable:
    """Read-only candidate rows, shared by trees with exactly the same layout.

    Types are alternatives of a position, not copies of its dependency frame.
    The table contains no R, gold label, trial answer, or tree-specific edges.
    Compatibility search structures are temporary, not part of saved S.
    """
    def __init__(self, units):
        self.slots, self.alternatives, by_slot = [], [], {}
        self.by_feature = defaultdict(list)
        cores, features, layouts = {}, {}, {}
        for raw in units:
            base = {k:v for k,v in raw.items() if k not in ('id', 'feature')}
            token = key(base)
            core = cores.get(token)
            if core is None:
                layout = tuple(base)
                layout = layouts.setdefault(layout, layout)
                core = cores[token] = _Fields(layout, base.values())
            token = key(raw['feature'])
            feature = features.setdefault(token, raw['feature'])
            unit = _Candidate(raw['id'], feature, core)
            slot_key = unit['kind'], tuple(unit['indices'])
            if slot_key not in by_slot:
                sid = by_slot[slot_key] = len(self.slots)
                self.slots.append(_Fields(_SLOT_FIELDS, (unit['kind'], frozenset(unit['indices']), [])))
            sid = by_slot[slot_key]
            aid = len(self.alternatives)
            self.alternatives.append(_Fields(_ALTERNATIVE_FIELDS, (sid, unit, feature)))
            self.slots[sid]['alternatives'].append(aid)
            self.by_feature[unit['kind'], key(feature)].append(aid)
        self.regular_ids = [s for s, slot in enumerate(self.slots) if slot['kind'] == 'regular']


class SDependencyFrame:
    """Shared read-only tree details, with no centre-type cross product."""
    __slots__ = ('parents', 'children', 'words', 'governors')

    def __init__(self, text, tree):
        self.words = surface_tokens(text, tree['spans'])
        self.parents, self.children = rule_adjacency(labeled_basic_edges(tree), self.words, tree['pos'])
        self.governors = basic_governors(tree['edges'], len(tree['spans']))

    def __retained_children__(self):
        return self.parents, self.children, self.words, self.governors


def concept_units(question,tree,resources,ner,tree_ne,*,pos=False,parts=False,centres=None):
    """Use the same accepted spans and routes for blind DA, centres and endpoints."""
    from nlp_module.named_entity_recognition import TRAINING_MC_VIEW, outside_training_bios
    regular, mwes = sf_candidate_blocks(question,tree,resources,ner=ner,
        tree_ne=tree_ne, pos_generalization=pos, centre_spans=centres, endpoint_parts=parts)
    units = sf_units(question,tree,resources,regular,ner,tree_ne=tree_ne)
    spans = tree['spans']
    if (ner or {}).get('protocol') == TRAINING_MC_VIEW:
        # The same boundary policy applies to centres and Concept endpoints.
        bios = set(map(tuple, ner['training_bios']))
        def allowed(unit):
            feature = unit['feature']
            if feature['kind'] != 'CON' or not feature['value'].startswith(('MCAT:', 'ECAT:')):
                return True
            ids = unit['indices']
            start, end = spans[ids[0]][0], spans[ids[-1]][1]
            return (start, end) in bios or outside_training_bios(start, end, bios)
        units = [unit for unit in units if allowed(unit)]
    elif (ner or {}).get('blind_role_vote') is not None and not ner.get('defer_boundary_filter'):
        report = ner['blind_role_vote']
        active = report.get('active_centres')
        # MAX/EXT lookup uses the dictionary form; its accepted BIO may include or omit "the".
        if changes := report.get('article_bios'):
            starts = {a: i for i, (a, _) in enumerate(spans)}
            adjusted = {}
            for unit in units:
                ids = unit['indices']
                feature = concept_id(unit['feature'])
                bio = f'{spans[ids[0]][0]}:{spans[ids[-1]][1]}'
                if unit['feature']['kind'] == 'CON' and bio in changes:
                    start = int(changes[bio].split(':')[0])
                    if start not in starts:
                        continue
                    unit = dict(unit, indices=list(range(starts[start], ids[-1]+1)))
                adjusted[unit['concept'], feature, tuple(unit['indices'])] = unit
            units = list(adjusted.values())
        def selected(unit):
            ids = unit['indices']
            bio = f'{spans[ids[0]][0]}:{spans[ids[-1]][1]}'
            return bio in report['winners'] and (
                active is None or concept_id(unit['feature']) in active.get(bio, ()))
        units = [unit for unit in units if selected(unit)]
    return units, mwes


def _root_concept_nodes(units, resources):
    rec = resources['recognition']
    return concept_nodes((u['indices'],concept_endpoint(u['feature'],
        rec['concepts'][u['concept']])) for u in units)


class SpanGraph:
    """Tree-local matching adapter over factored S rows (legacy API name).

    Dependency geometry stays attached to this actual tree. Candidate rows
    may be shared, but bindings/proofs/compatibility caches may not be.
    """
    def __init__(self, question, tree, resources, *, centre_spans=None, pos_generalization=False, ner=None,
                 _tables=None, _dependency_frames=None, seed_ne_bios=None):
        self.question, self.tree, self.resources = question, tree, resources
        from nlp_module.named_entity_recognition import blind_annotation
        ner = blind_annotation(ner, schema=resources.get('schema'))
        tree_ne = tree_roc_types(tree, ner, seed_ne_bios=seed_ne_bios)
        endpoint_res = resources.get('endpoint_resources',resources)
        if endpoint_res is resources:
            all_units, self.mwes = concept_units(question,tree,resources,ner,tree_ne,pos=pos_generalization,parts=True)
            units = [u for u in all_units if (not self.mwes or allows_span(u['indices'],self.mwes)) and
                (centre_spans is None or (tree['spans'][u['indices'][0]][0],
                 tree['spans'][u['indices'][-1]][1]) in centre_spans[u['kind']])]
        else:
            units,self.mwes = concept_units(question,tree,resources,ner,tree_ne,pos=pos_generalization,centres=centre_spans)
            all_units,_ = concept_units(question,tree,endpoint_res,ner,tree_ne,parts=True)
        nodes = _root_concept_nodes(all_units,endpoint_res)
        dependency_key = key([tree['edges'],tree['basic_deprels'],tree['spans']]) if _dependency_frames is not None else None
        frame = _dependency_frames.get(dependency_key) if _dependency_frames is not None else None
        if frame is None:
            frame = SDependencyFrame(question['text'],tree)
            if _dependency_frames is not None:
                _dependency_frames[dependency_key] = frame
        self.dependency_frame = frame
        end_key = ('endpoints',frame.governors,tuple((n['indices'],n['value']) for n in nodes)) if _tables is not None else None
        self.concept_endpoints = _tables.get(end_key) if _tables is not None else None
        if self.concept_endpoints is None:
            self.concept_endpoints = endpoint_index(nodes, frame.governors)
            if _tables is not None:
                _tables[end_key] = self.concept_endpoints
        # Factor typed centres from their common tree-local candidate. Keep
        # every original candidate ID/order and every compatibility binding.
        # Temporary interning keys disappear when construction finishes.
        token = key(units) if _tables is not None else None
        table = _tables.get(token) if _tables is not None else None
        if table is None:
            table = SObservationTable(units)
            if _tables is not None:
                _tables[token] = table
        self.observations = table
        self._edges, self._indexes = {}, {}
        self._geometry = {}
        # All caches are owned by this one immutable tree/recognition graph.
        self.feasible = lru_cache(maxsize=8192)(self._feasible)
        self._regular_dag = lru_cache(maxsize=1)(self._make_regular_dag)

    # Public adapters use the same row ordering and IDs as the old graph.
    @property
    def parents(self): return self.dependency_frame.parents
    @property
    def children(self): return self.dependency_frame.children
    @property
    def words(self): return self.dependency_frame.words
    @property
    def slots(self): return self.observations.slots
    @property
    def alternatives(self): return self.observations.alternatives
    @property
    def by_feature(self): return self.observations.by_feature
    @property
    def by_token(self):
        # Diagnostic compatibility view; no matching path consumes this index.
        result = defaultdict(set)
        for sid, slot in enumerate(self.slots):
            for token in slot['indices']:
                result[token].add(sid)
        return result
    @property
    def regular_ids(self): return self.observations.regular_ids

    @property
    def units(self):
        # Compatibility inspection view; there is no second permanent list.
        return [dict(alt['unit']) for alt in self.alternatives]

    def __getstate__(self):
        # Private sentence storage saves details, not bound function caches.
        return {k: v for k, v in self.__dict__.items() if k not in ('feasible', '_regular_dag')}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.feasible = lru_cache(maxsize=8192)(self._feasible)
        self._regular_dag = lru_cache(maxsize=1)(self._make_regular_dag)

    def _make_regular_dag(self):
        allowed = tuple(self.regular_ids)
        return allowed, IntervalChoices([dict(indices=sorted(self.slots[s]['indices'])) for s in allowed])


    def _feasible(self, required, forbidden):
        required, forbidden = set(required), set(forbidden)
        if required & forbidden:
            return None
        occupied = set()
        for s in required:
            if occupied & self.slots[s]['indices']:
                return None
            occupied.update(self.slots[s]['indices'])
        allowed, dag = self._regular_dag()
        index = {s: i for i, s in enumerate(allowed)}
        if not required <= index.keys():
            return None
        path = dag.witness([index[s] for s in required], [index[s] for s in forbidden if s in index])
        return None if path is None else tuple(allowed[i] for i in path)

    def edges(self, sid):
        if sid in self._edges:
            return self._edges[sid]
        bound = self.slots[sid]['indices']
        token = tuple(sorted(bound)), None
        if token not in self._geometry:
            self._geometry[token] = geometry(bound, self.parents, self.children, self.words,
                governors=self.dependency_frame.governors, pos=self.tree['pos'], mwes=self.mwes,
                unique_paths=True, concepts=self.concept_endpoints)
        structure = self._geometry[token]
        result = self._edges[sid] = [dict(raw=raw, projected=raw, semantic=raw, endpoint=None,
            paths=paths)
            for raw,paths in structure['paths'].items()]
        return result

    def _edge_options(self, sid, *, projected):
        index_key = (sid, 'projected')
        if index_key not in self._indexes:
            index = defaultdict(list)
            for edge in self.edges(sid):
                index[edge['projected']].append(edge)
            self._indexes[index_key] = index
        return self._indexes[index_key].get(projected, ())

    def bind(self, centre, edges):
        if edges:
            deps = tuple(edge['projected'] for edge in edges)
            # Memoize syntax only, never a tree-specific witness. Oversized
            # patterns follow the same validation without entering the cache.
            shape = (_binding_shape if len(deps) == 1 and sum(map(len,deps)) <= 2048
                     else _binding_shape.__wrapped__)(deps)
            if shape is None or (shape and not same_path(shape,
                    {edge['projected']:edge['paths'] for edge in edges})):
                return None
        alt = self.alternatives[centre]
        sid = alt['slot']
        assignments = {sid: centre}
        for edge in edges:
            endpoint = edge['endpoint']
            if endpoint is not None:
                target = self.alternatives[endpoint]['slot']
                if target in assignments and assignments[target] != endpoint:
                    return None
                assignments[target] = endpoint
        if len({e['raw'] for e in edges}) != len(edges):
            return None
        witness = self.feasible(tuple(sorted(assignments)), ())
        return None if witness is None else (witness, assignments)

    def record(self, centre, edges, binding):
        alt = self.alternatives[centre]
        unit = alt['unit']
        ids = unit['indices']
        span = (self.tree['spans'][ids[0]][0], self.tree['spans'][ids[-1]][1])
        pattern = dict(kind=unit['kind'], base=dict(kind='CON', value=unit['concept']),
                       deps=sorted(e['semantic'] for e in edges))
        return dict(kind=unit['kind'], span=span, tree_id=self.tree['tree_id'],
                    recognition_pattern=pattern, base=alt['feature'], deps=sorted(e['projected'] for e in edges),
                    centre=centre, edges=edges, witness=binding)

    def syntax_matching_edges(self, centre, edges):
        """Keep bindings whose Concept BIOs pass the shared syntax filter."""
        rejected = getattr(self, 'boundary_rejected', ())
        active = getattr(self, 'boundary_active_centres', None)
        if not rejected and active is None:
            return edges
        spans = self.tree['spans']
        def accepted(ids, value):
            span = spans[ids[0]][0],spans[ids[-1]][1]
            return span not in rejected and (active is None or value in active.get(span, ()))
        alt = self.alternatives[centre]
        ids = alt['unit']['indices']
        bound = frozenset(ids)
        feature = alt['feature']
        if feature['kind'] in ('CON', 'NER') and not accepted(ids,concept_id(feature)):
            return None
        filtered = []
        for edge in edges:
            atom = json.loads(edge['projected'])
            if atom['kind'] != 'CON':
                filtered.append(edge)
                continue
            paths = []
            for path in edge['paths']:
                # One named endpoint may have several actual BIO witnesses.
                # Reject this path only if none of its matching BIOs survives.
                if any(node['value'] == atom['value'] and node.get('head') == path[-1]
                       and bound.isdisjoint(node['indices'])
                       and (len(path) != 3 or path[1] not in node['indices'])
                       and accepted(node['indices'],node['value'])
                       for _, node in self.concept_endpoints.get(path[-1], ())):
                    paths.append(path)
            if not paths:
                return None
            filtered.append(edge if len(paths) == len(edge['paths']) else dict(edge, paths=paths))
        return edges if all(a is b for a, b in zip(edges, filtered)) else tuple(filtered)

    def _accepted_bindings(self, centre, options, bind):
        for edges in product(*options):
            witness = bind(centre, edges)
            if witness is None:
                continue
            accepted = SpanGraph.syntax_matching_edges(self, centre, edges)
            if accepted is None:
                continue
            if accepted is not edges:
                witness = bind(centre, accepted)
                if witness is None:
                    continue
            yield accepted, witness

    def requests_at(self, kind, visited):
        """Enumerate valid paths at the BIOs and feature levels actually searched."""
        spans = self.tree['spans']
        for centre, alt in enumerate(self.alternatives):
            if alt['unit']['kind'] != kind:
                continue
            ids = alt['unit']['indices']
            span = spans[ids[0]][0], spans[ids[-1]][1]
            levels = visited.get(span)
            if not levels:
                continue
            base = alt['feature']
            prefix = (*span, base['kind'], base['value'])
            if 0 in levels and any(self._accepted_bindings(centre, (), self.bind)):
                yield (*prefix, '')
            if levels == {0}:
                continue
            for edge in self.edges(alt['slot']):
                raw = edge['raw']
                if json.loads(raw)['depth'] in levels and any(self._accepted_bindings(centre, [[edge]], self.bind)):
                    yield (*prefix, raw)

    def _query_bindings(self, kind, view, *, base_key=None, excluded_spans=()):
        _check_query_shape(view['deps'])
        excluded_spans = frozenset(excluded_spans)
        bind = self.bind
        for centre in self.by_feature.get((kind, base_key if base_key is not None else key(view['base'])), ()):
            ids = self.alternatives[centre]['unit']['indices']
            span = self.tree['spans'][ids[0]][0], self.tree['spans'][ids[-1]][1]
            if span in excluded_spans:
                continue  # Keep the node as an endpoint; do not search its outgoing rule conditions.
            sid = self.alternatives[centre]['slot']
            options = [self._edge_options(sid, projected=d) for d in view['deps']]
            if any(not option for option in options):
                continue
            for edges, binding in SpanGraph._accepted_bindings(self, centre, options, bind):
                yield centre, edges, binding

    def query(self, kind, view, *, base_key=None, excluded_spans=()):
        found = {}
        for centre, edges, binding in self._query_bindings(kind, view, base_key=base_key,
                                                         excluded_spans=excluded_spans):
            record = self.record(centre, edges, binding)
            found[record_key(record)] = record
        return list(found.values())

    def query_index(self, index, *, excluded_spans=(), spans=None):
        """Match indexed rule conditions; optionally collect positions for RSO."""
        excluded = frozenset(excluded_spans)
        found = {}
        bind = self.bind
        for base in index.by_base:
            centres = self.by_feature.get(base)
            if not centres:
                continue
            for centre in centres:
                alt = self.alternatives[centre]
                ids = alt['unit']['indices']
                span = self.tree['spans'][ids[0]][0], self.tree['spans'][ids[-1]][1]
                if span in excluded:
                    continue
                sid = alt['slot']
                available = ({edge['projected'] for edge in self.edges(sid)}
                             if index.needs_edges(base) else ())
                for identity,deps in index.patterns(base, available):
                    if spans is not None and (identity, span) in spans:
                        continue
                    options = [self._edge_options(sid, projected=d) for d in deps]
                    for edges, binding in SpanGraph._accepted_bindings(self, centre, options, bind):
                        if spans is not None:
                            spans.add((identity,span))
                            break
                        record = self.record(centre, edges, binding)
                        found.setdefault(identity, {})[record_key(record)] = record
        return found

    def matched_frame(self, record):
        """Decision details from an already bound hit, without rebuilding S.

        bind/query already established the same-tree compatibility witness.
        Retain only the executed dependencies and their actual tree-local paths;
        the full diagnostic adapter below remains available for inspection.
        """
        from learning_stage.dependency_discovery import center_base
        unit = self.alternatives[record['centre']]['unit']
        if unit['kind'] != 'regular':
            raise ValueError('Parent-scoped matching is retired')
        paths = {edge['raw']: edge['paths'] for edge in record['edges']}
        return dict(tree_id=record['tree_id'],
            base=center_base(unit['concept'], unit['kind'], feature=unit.get('feature')),
            deps=sorted(paths), center_indices=list(unit['indices']), dependency_paths=paths,
            hsa_concept_name=unit['concept'], recognition_concept=unit['concept'],
            hsa_dep_concepts={}, matching_base=dict(record['base']), matching_deps={})


def record_key(record):
    # Private identity only. Public DD patterns and exported details retain
    # their canonical JSON form. Avoid serializing each tree hit twice.
    pattern, base = record['recognition_pattern'], record['base']
    return (record['kind'], tuple(record['span']), pattern['kind'],
            pattern['base']['kind'], pattern['base']['value'], tuple(pattern['deps']),
            base['kind'], base['value'], tuple(record['deps']))


def candidate_graphs(question, trees, resources, **recognition_options):
    """Enumerate observable Concepts; share tables only within this sentence."""
    # Intern exact blind observation layouts within ONE sentence/channel.
    # The interning keys are temporary; live trees retain only table refs.
    tables, frames = {}, {}
    routed = 'sentence_roc_types' in next(iter(resources.get('schema', {}).values()), {})
    ner = recognition_options.get('ner')
    if routed and ner is not None and 'blind_role_vote' not in ner:
        recognition_options['ner'] = dict(ner, defer_boundary_filter=True)
    return [SpanGraph(question, tree, resources, _tables=tables,
        _dependency_frames=frames, **recognition_options) for tree in trees]


class SentenceGraph:
    def __init__(self, question, trees, resources, *, boundary_report=None, **recognition_options):
        from nlp_module.named_entity_recognition import TRAINING_MC_VIEW, require_training_mc
        from nlp_module.NLP_stanza_toolkit import MATCH_BOUNDARY_POLICY

        self.boundary_report = None
        ner = recognition_options.get('ner')
        if (ner or {}).get('protocol') == TRAINING_MC_VIEW:
            require_training_mc()
        elif trees and 'sentence_roc_types' in next(iter(resources.get('schema', {}).values()), {}):
            if not boundary_report or boundary_report.get('matching_policy') != MATCH_BOUNDARY_POLICY:
                raise ValueError('Missing or stale Concept boundary details; run GVC before conversion')
            self.boundary_report = boundary_report
            recognition_options['ner'] = dict(ner, blind_role_vote=boundary_report, defer_boundary_filter=False)
        self.graphs = candidate_graphs(question, trees, resources, **recognition_options)
        report = self.boundary_report
        if report is None:
            return
        winners = set(report['winners'])
        rejected = frozenset(tuple(map(int, span.split(':'))) for span in report['candidate_bios']
                             if span not in winners)
        # Every tree consults the same sentence-level decision; no matcher mutates it.
        active = None
        if 'active_centres' in report:
            active = {tuple(map(int, span.split(':'))): frozenset(values)
                      for span, values in report['active_centres'].items()}
        for graph in self.graphs:
            graph.boundary_rejected = rejected
            if active is not None:
                graph.boundary_active_centres = active

    @staticmethod
    def _merge_bindings(found, graph, records, *, indexed=False):
        for entry in records:
            if indexed:
                identity, record = entry
            else:
                record = entry
                identity = record_key(record)
            item = found.get(identity)
            if item is None:
                item = found[identity] = dict(record=record, trees=set(), graph=graph, proofs={})
            tid = record['tree_id']
            item['trees'].add(tid)
            item['proofs'][tid] = graph, record

    def query(self, kind, view, *, excluded_spans=()):
        found = {}
        base_key = key(view['base'])
        for graph in self.graphs:
            records = graph.query(kind, view, base_key=base_key, excluded_spans=excluded_spans)
            self._merge_bindings(found, graph, records)
        return found

    def query_index(self, index, *, excluded_spans=()):
        found = {}
        for graph in self.graphs:
            for identity, records in graph.query_index(index, excluded_spans=excluded_spans).items():
                self._merge_bindings(found.setdefault(identity, {}), graph, records.items(), indexed=True)
        return found
