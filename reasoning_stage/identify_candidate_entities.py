"""(2) Identify Candidate Entities — collect all observable NE, MAX and EXT routes."""
from collections import defaultdict
from functools import lru_cache
import re

from learning_stage.concept_identification import concept_id, lexical_id


@lru_cache(maxsize=8192)
def _member_pattern(word):
    return re.compile(r'(?<!\w)(?=' + re.escape(word) + r'(?!\w))')


def identify_candidate_entities(text, schema, span_types):
    """Blind NE/MAX/EXT union, before any syntax veto or selected-rule lookup."""
    candidates = defaultdict(set)
    if not schema:
        for bio, types in span_types.items():
            span = tuple(map(int, bio.split(':')))
            for tag in types:
                candidates[span].add(('', 'NE', 'NE:' + tag))
        return candidates

    for label, info in schema.items():
        route = info.get('concept_route', '')
        for span, concept in _lexical_candidates(text, label, info, route):
            candidates[span].add(concept)
        if 'NE' not in route:
            continue
        allowed = set(info.get('ner_values', ()))
        for bio, types in span_types.items():
            for tag in allowed.intersection(types):
                span = tuple(map(int, bio.split(':')))
                candidates[span].add((label, 'NE', 'NE:' + tag))
    return candidates


def _lexical_candidates(text, label, info, route):
    if 'MAX' in route:
        kind, field = 'MAX', 'hybrid_max_forms'
    elif 'EXT' in route:
        kind, field = 'EXT', 'hybrid_ext_forms'
    else:
        return
    members = info.get(field, info.get('lexicon_forms'))
    if members is None:
        members = set(info.get('original', ()))
        if kind == 'EXT':
            members.update(info.get('extended', ()))
    name = info.get('concept_name', label.rsplit('.', 1)[-1])
    centre = lexical_id(info, name)
    for word in members:
        if not word:
            continue
        for match in _member_pattern(word).finditer(text):
            start = match.start()
            yield (start, start + len(word)), (label, kind, centre)


def graph_candidates(graphs):
    """Collect centres and endpoints when checking an existing sentence graph."""
    for graph in graphs:
        spans = graph.tree['spans']
        for alt in graph.alternatives:
            feature = alt['feature']
            if feature['kind'] in ('CON', 'NER'):
                ids = alt['unit']['indices']
                yield (spans[ids[0]][0], spans[ids[-1]][1]), feature
        for nodes in graph.concept_endpoints.values():
            for _, node in nodes:
                ids = node['indices']
                yield (spans[ids[0]][0], spans[ids[-1]][1]), dict(kind='CON', value=node['value'])


def add_graph_centres(pool, observations):
    """Include graph-only centres without duplicating a lexical or NER route."""
    for span, feature in observations:
        if not feature.get('value'):
            continue
        centre = concept_id(feature)
        if any(c[2] == centre for c in pool[span]):
            continue
        route = 'MAX'
        if centre.startswith('NE:'):
            route = 'NE'
        elif centre.startswith('ECAT:'):
            route = 'EXT'
        pool[span].add((centre.split(':', 1)[-1], route, centre))


def contested_spans(spans):
    """Only distinct, intersecting half-open spans compete. Adjacent spans do not."""
    contested = set()
    furthest = None
    for span in sorted(set(spans)):
        if furthest and span[0] < furthest[1]:
            contested.update((furthest, span))
        if not furthest or span[1] > furthest[1]:
            furthest = span
    return contested
