"""(3a) Grammaticality Check — mask competing spans in admitted original CTs."""
from collections import defaultdict


POLICY = 'snips-ct-mask-five-predicate-frames'
_CLAUSES = {'S', 'SQ', 'SBAR', 'SBARQ'}
# Surface forms, grouped by the complement they can introduce. A verb such
# as "taste" links an adjective but takes an object in "taste the soup".
_BE = frozenset("be am is are was were been being 'm 's 're".split())
_REMAIN = frozenset("remain remains remained remaining".split())
_STAY = frozenset("stay stays stayed staying".split())
_BECOME = frozenset("become becomes became becoming".split())
_SEEM = frozenset("seem seems seemed seeming".split())
COPULAS = {
    'NP': _BE | _REMAIN | _BECOME | _SEEM,
    'ADVP': _BE | _REMAIN | _STAY,
    'ADJP': _BE | _REMAIN | _STAY | _BECOME | _SEEM | frozenset("""
        appear appears appeared appearing
        feel feels felt feeling
        look looks looked looking
        sound sounds sounded sounding
        smell smells smelled smelt smelling
        taste tastes tasted tasting
        get gets got gotten getting
        grow grows grew grown growing
        turn turns turned turning
        go goes went gone going
        fall falls fell fallen falling
        keep keeps kept keeping
        prove proves proved proven proving
    """.split()),
}

# First match wins. SVC checks the copula before SVO; SVOO records the
# shared NP NP shape once, without inferring the second NP's semantic role.
_OBJECT = {'NP', *_CLAUSES}
PREDICATE_FRAMES = {
    'SV':   (),
    'SVC':  (set(COPULAS),),
    'SVO':  (_OBJECT,),
    'SVOO': (_OBJECT, _OBJECT),
    'SVOC': (_OBJECT, {'ADJP', 'NP'}),
}


def _parts(node):
    """Only phrase/clause children; preterminal labels are never consulted."""
    return [c for c in node['children'] if c['children']]


def _time_np(node, times):
    return node['cat'] == 'NP' and (
        'TMP' in node['functions'] or (node['start'], node['end']) in times)


def _subjectless(node):
    return node['cat'] == 'S' and [c['cat'] for c in _parts(node)] == ['VP']


def _subclauses(node):
    """Stop at the nearest embedded clause; it will handle its own children."""
    for child in _parts(node):
        if child['cat'] in _CLAUSES:
            yield child
        else:
            yield from _subclauses(child)


def _copular(predicate, complement):
    """Only look at direct words of this VP or flat SQ, never inside its arguments."""
    forms = COPULAS.get(complement)
    return forms is not None and any(
        child['word'].casefold().replace('’', "'") in forms
        for child in predicate['children'] if not child['children'])


def _vp_parts(vp, front):
    """A chain of nested VPs realizes one predicate, not a chain of clauses."""
    while True:
        parts = _parts(vp)
        core = [p for p in parts if p['cat'] not in {'PP', 'ADVP'}]
        if len(core) != 1 or core[0]['cat'] != 'VP':
            return vp, parts, front
        vp = core[0]


def _predicate(node, parts, front, main):
    """Normalize inversion, fronting and omitted subjects before frame matching."""
    kind = node['cat']
    core = [p for p in parts if p['cat'] not in {'PP', 'ADVP'}]
    if kind in {'S', 'SQ'} and len(core) == 2 and core[1]['cat'] == 'VP':
        if core[0]['cat'] in {'NP', 'S', 'SBAR'}:
            return _vp_parts(core[1], front)
    # A flat SQ needs a complement or a fronted phrase, not just a subject.
    if kind == 'SQ' and core and core[0]['cat'] == 'NP' and not any(c['cat'] == 'VP' for c in core):
        if front or len(core) > 1:
            return node, core[1:], front
        # In "Is she here?" the only complement was excluded from core.
        adverbs = [p for p in parts if p['cat'] == 'ADVP']
        if adverbs and _copular(node, 'ADVP'):
            return node, adverbs, front
    if kind == 'VP':
        vp = node
    elif kind in {'S', 'SQ'} and len(core) == 1 and core[0]['cat'] == 'VP':
        vp = core[0]
    else:
        return None
    if front == 'WHNP':
        return _vp_parts(vp, None)  # The WH phrase is the subject.
    if (main and not front) or (not main and _subjectless(node)):
        return _vp_parts(vp, front)
    return None


def _frames(predicate, parts, front, times):
    """The normalized predicate already supplies SV. Match its remaining slots."""
    slots = []
    adv = front == 'WHADVP'
    for item in parts:
        cat = item['cat']
        if cat in {'PP', 'ADVP'} or _time_np(item, times):
            adv |= cat == 'ADVP'
            continue
        if cat in _CLAUSES:
            # Count a clausal object as one slot. Adjuncts still recurse below.
            if item['functions'] & {'TMP', 'ADV', 'PRP', 'MNR', 'LOC'}:
                continue
            children = _parts(item)
            if (slots or front) and (_subjectless(item) or
                                     (children and children[0]['cat'] == 'WHADVP')):
                continue
        slots.append(cat)
    if front in {'WHNP', 'WHADJP'}:
        slots.append(front[2:])

    if not slots and adv:
        slots.append('ADVP')
    for name, frame in PREDICATE_FRAMES.items():
        if len(slots) != len(frame) or not all(cat in allowed for cat, allowed in zip(slots, frame)):
            continue
        if name == 'SVC' and not _copular(predicate, slots[0]):
            if slots[0] == 'ADVP':
                return ('SV',)  # The adverb modifies a non-copular verb.
            continue
        return (name,)
    return ()


def clause_frames(nodes, *, times=(), trace=None):
    """Match locally first. An unmatched embedded clause invalidates its parent."""
    def match(node, main=False):
        parts = _parts(node)
        front = None
        scope = (node,)
        # A WH/complementizer wrapper and its body represent a single clause.
        if node['cat'] in {'SBAR', 'SBARQ'}:
            if not parts or parts[-1]['cat'] not in {'S', 'SQ', 'VP'}:
                return ()
            if node['cat'] == 'SBARQ':
                if len(parts) != 2 or not parts[0]['cat'].startswith('WH'):
                    return ()
                front = parts[0]['cat']
            elif any(not p['cat'].startswith('WH') for p in parts[:-1]):
                return ()
            # Check clauses inside the fronted phrase as well as the body,
            # without treating the body's S/SQ as a second clause.
            scope = parts
            node = parts[-1]
            parts = _parts(node)

        predicate = _predicate(node, parts, front, main)
        frames = _frames(*predicate, times) if predicate is not None else ()
        if trace is not None:
            trace.append((node['start'], node['end'], frames))
        if not frames:
            return ()
        for phrase in scope:
            for child in _subclauses(phrase):
                if not match(child):
                    return ()
        return frames

    root = nodes[-1]
    if root['cat'] == 'ROOT' and len(root['children']) == 1:
        root = root['children'][0]
    return match(root, main=True)


def _token_ranges(spans, ranges):
    """Map exact character boundaries to half-open intervals in the original CT."""
    starts = {a: i for i, (a, _) in enumerate(spans)}
    ends = {b: i + 1 for i, (_, b) in enumerate(spans)}
    return {(a, b): (starts[a], ends[b]) for a, b in ranges if a in starts and b in ends and a < b}


def time_tokens(spans, times):
    return set(_token_ranges(spans, times).values())


def _without_span(node, start, end):
    """Copy only affected paths. Preserve all outside nodes and original token indices."""
    if node['end'] <= start or end <= node['start']:
        return node
    if start <= node['start'] and node['end'] <= end:
        return None
    children = [kept for child in node['children']
                if (kept := _without_span(child, start, end)) is not None]
    return dict(node, children=children) if children else None


def _mask_checks(spans, rows, admitted, times):
    candidates = [r['span'] for r in rows if r['contested']]
    intervals = _token_ranges(spans, candidates)
    checks = {}
    for p in candidates:
        if not admitted:
            checks[p] = dict(skipped='no_original_frame')
            continue
        if p not in intervals:
            checks[p] = dict(skipped='unaligned_candidate')
            continue
        start, end = intervals[p]
        # A partially masked phrase cannot inherit the full SUTime mention.
        intact = {(a, b) for a, b in times if b <= start or end <= a}
        passed = []
        for rank, root in admitted.items():
            masked = _without_span(root, start, end)
            if masked is not None and clause_frames([masked], times=intact):
                passed.append(rank)
        checks[p] = dict(removed=[tuple(s) for s in spans[start:end]], total=len(admitted),
                         passed=passed, reject=not passed)
    return checks


def grammaticality_check(text, spans, analyses, rows, dt_trees, parser, temporal):
    """Only recheck admitted original CTs; never retag, reparse or consult DT edges."""
    admitted = {}
    supports, patterns = defaultdict(list), defaultdict(set)
    times = time_tokens(spans, temporal)
    for rank, (nodes, tags) in enumerate(analyses, 1):
        frames = clause_frames(nodes, times=times)
        if frames:
            admitted[rank] = nodes[-1]
            for span in tags:
                supports[span].append(rank)
                patterns[span].update(frames)

    checks = _mask_checks(spans, rows, admitted, times)
    removed = []
    for row in rows:
        p = row['span']
        row['supporting_ct'] = supports[p]
        row['deletion'] = checks.get(p)
        row['grammar_rejected'] = checks.get(p, {}).get('reject', False)
        row['kept'] = not row['grammar_rejected']
        if row['grammar_rejected']:
            removed.append(dict(span=p, concepts=row['concepts'], reason='no_template_after_deletion'))
    return dict(mode='original_ct_mask', dependency_trees_voted=0,
                template_trees=len(admitted), admitted_ct=list(admitted), removed=removed,
                template_winners=[dict(span=p, patterns=sorted(patterns[p])) for p in supports if supports[p]],
                sutime_spans=sorted(temporal), candidates=rows, kept=sorted(row['span'] for row in rows if row['kept']))
