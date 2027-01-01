"""(3b) NE-Constituent Compliance Check — one admitted CT suffices."""
from collections import defaultdict


_NE_PHRASES = {
    **{'NE:' + t: {'NP'} for t in 'NORP FAC ORG GPE LOC PRODUCT EVENT WORK_OF_ART LAW LANGUAGE'.split()},
    'NE:PERSON': {'NP:proper'},
    'NE:DATE': {'NP', 'ADVP'}, 'NE:TIME': {'NP', 'ADVP'},
    **{'NE:' + t: {'QP'} for t in 'PERCENT MONEY QUANTITY ORDINAL CARDINAL'.split()},
}


def _phrase_votes(analyses):
    votes = defaultdict(list)
    for _, tags in analyses:
        for span, types in tags.items():
            votes[span].append(types)
    return votes


def _ner_matching(rows, phrases, total):
    """A contested NE needs its own exact constituent on at least one admitted CT."""
    for row in rows:
        span = row['span']
        concepts = row['concepts']
        lexical = any(route in ('MAX', 'EXT') for _, route, _ in concepts)
        checks = {}
        active = []
        for concept in concepts:
            _, route, centre = concept
            if route != 'NE':
                active.append(concept)
                continue
            if lexical:
                continue
            if not row['contested']:
                active.append(concept)
                continue

            if centre not in checks:
                allowed = _NE_PHRASES.get(centre, set())
                votes = sum(not allowed.isdisjoint(tags) for tags in phrases[span])
                checks[centre] = dict(centre=centre, types=sorted(allowed), votes=votes,
                                      total=total, weight=votes / total if total else 0.0)
            if checks[centre]['votes']:
                active.append(concept)
        row.update(kept=bool(active), active_concepts=active,
                   lexical_overlap=[span] if lexical else [], checks=list(checks.values()))


def _resolve_time(rows, confirmed_spans):
    """Only an exact SUTime match to an existing outer NE can settle a nested pair."""
    eligible = {}
    for row in rows:
        if not row['contested'] or row['lexical_overlap']:
            continue
        time_ne = {c for c in row['concepts'] if c[0] == 'timeRange'
                   and c[1] == 'NE' and c[2] in ('NE:DATE', 'NE:TIME')}
        if time_ne:
            eligible[row['span']] = time_ne

    confirmed, fragments = set(), set()
    for outer in eligible:
        if outer not in confirmed_spans:
            continue
        for inner in eligible:
            if outer != inner and outer[0] <= inner[0] and inner[1] <= outer[1]:
                confirmed.add(outer)
                fragments.add(inner)

    # A confirmed outer span can itself occur inside a longer time expression.
    for row in rows:
        span = row['span']
        if span in confirmed:
            row['active_concepts'] = sorted(set(row['active_concepts']) | eligible[span])
            row['sutime'] = 'confirmed_outer'
        elif span in fragments:
            row['active_concepts'] = sorted(set(row['active_concepts']) - eligible[span])
            row['sutime'] = 'internal_fragment'
        else:
            continue
        row['kept'] = bool(row['active_concepts'])


def ne_constituent_compliance_check(rows, admitted, temporal):
    """Neither constituent support nor SUTime may revive a grammar veto."""
    survivors = []
    for row in rows:
        if row['grammar_rejected']:
            row.update(active_concepts=[], lexical_overlap=[], checks=[])
        else:
            survivors.append(row)
    _ner_matching(survivors, _phrase_votes(admitted), len(admitted))
    _resolve_time(survivors, temporal)
    for row in rows:
        row['compliant_concepts'] = row['active_concepts']
