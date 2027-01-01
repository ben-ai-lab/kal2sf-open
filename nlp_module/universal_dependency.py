"""(4) NLP Module (UD) — Universal Dependencies for constrained BIOs, R and S."""
import heapq
from math import exp, fsum, isfinite
from typing import Any, Mapping, Sequence


def tree_weights(trees):
    """Normalize the native scores over this sentence's distinct legal Top-K trees."""
    scores = {tree['tree_id']: tree['parse_score'] for tree in trees}
    if not scores or len(scores) != len(trees) or not all(map(isfinite, scores.values())):
        raise ValueError('Expected distinct tree IDs with finite parse scores')
    best = max(scores.values())
    weights = {i: exp(score - best) for i, score in scores.items()}
    total = fsum(weights.values())
    return {i: w / total for i, w in weights.items()}


def dependency_edges(
    dependency: Mapping[str, Sequence[Any]],
) -> list[tuple[int, int]]:
    """Return zero-based ``(governor, dependent)`` edges from a cache row."""
    return [
        (int(head) - 1, dependent)
        for dependent, head in enumerate(dependency["heads"])
        if int(head) > 0
    ]


def labeled_basic_edges(tree):
    labels = tree['basic_deprels']
    return [(h, d, labels[d]) for h, d in tree['edges']]


def basic_native(head_rows, relations, labels):
    return [dict(heads=heads[1:],
                 deprels=tuple(labels[relations[d, h]] for d, h in enumerate(heads) if d))
            for heads in head_rows]


def dependency_portal(heads, start, end):
    """1-based half-open span, with heads[0] the virtual root."""
    entries = [i for i in range(start,end) if not start <= heads[i] < end]
    if len(entries) != 1:
        return None
    h, = entries
    if any(start <= p < end and p != h and not start <= i < end
           for i,p in enumerate(heads[1:],1)):
        return None
    return h


def validate_constraints(n, required):
    req = sorted(set(tuple(x) for x in required))
    if any(not 0 <= a < b <= n or b-a < 2 for a, b in req):
        raise ValueError('Invalid multi-token constraint')
    if any(a < c < b < d or c < a < d < b for a, b in req for c, d in req):
        raise ValueError('Crossing constraints cannot belong to one CT')
    return req


def direct_kbest(scores, spans, k):
    """Exact top K distinct single-root head vectors (not alternative edge labels).

    A relaxed best tree upper-bounds its partition. Split a violated span by
    its possible portal, *only if needed*. For a valid winner, split remaining
    trees by first different head. Both splits are exhaustive and disjoint.
    """
    from itertools import count
    import numpy as np
    from stanza.models.common.chuliu_edmonds import chuliu_edmonds_one_root
    scores = np.asarray(scores,dtype=np.float64)
    n = len(scores)-1
    if n < 1 or scores.shape != (n+1,n+1) or k < 1:
        raise ValueError('Invalid dependency score matrix or K')
    spans = tuple((a+1,b+1) for a,b in validate_constraints(n,spans) if b-a>1)
    rows = np.arange(1,n+1)
    finite = np.isfinite(scores)
    np.fill_diagonal(finite, False)
    finite[0] = False
    if not finite[1:].any(axis=1).all(): raise ValueError('Token without a possible governor')
    values = scores[finite]
    centered = scores-values.max()
    floor = -(n+1)*(values.max()-values.min()+1)
    heap, serial = [], count()
    def push(mask, first):
        if not mask[1:].any(axis=1).all() or not mask[1:,0].any():return
        # Any legal tree scores above any tree that uses the finite sentinel.
        h = chuliu_edmonds_one_root(np.where(mask,centered,floor))
        if not mask[rows,h[1:]].all():return
        value = float(scores[rows,h[1:]].sum())
        heapq.heappush(heap,(-value,tuple(map(int,h)),next(serial),mask,first))
    push(finite,1)
    out=[]
    while heap and len(out)<k:
        neg, h, _, mask, first = heapq.heappop(heap)
        bad=next(((a,b) for a,b in spans if dependency_portal(h,a,b) is None),None)
        if bad:
            a,b=bad
            outside=[*range(a),*range(b,n+1)]
            for p in range(a,b):
                child=mask.copy()
                other=[i for i in range(a,b) if i!=p]
                child[p,a:b]=False
                child[np.ix_(other,outside)]=False
                child[np.ix_(outside,other)]=False
                push(child,first)
            continue
        out.append((-neg,h))
        if len(out)==k:break
        prefix=mask.copy()
        for i in range(first,n+1):
            p=h[i]
            if np.count_nonzero(prefix[i])>1:
                child=prefix.copy();child[i,p]=False
                push(child,i)
                prefix[i]=False;prefix[i,p]=True
    if not out:raise ValueError('No single-root dependency tree satisfies all spans')
    return out


def nlp_module_ud(text, seed, ner, instructions, parser):
    """Generate constrained Basic UD trees only when the model requests DA."""
    from nlp_module.named_entity_recognition import SNIPS_REASONING_VIEW

    syntax = seed if instructions is None else _constrained_trees(text, seed, parser, *instructions)
    if (ner or {}).get('protocol') == SNIPS_REASONING_VIEW:
        report = ner['blind_role_vote']
        syntax = dict(syntax, diagnostics=dict(syntax['diagnostics'], blind_role_vote=report,
                                               concept_boundary_vote=report))
    return syntax


def _constrained_trees(text, seed, parser, branches, eligible):
    """Decode each compatible Concept + MWE group once, then pool distinct Basic DTs."""
    from knowledge_base.Services_read import digest, key
    from nlp_module.BIO_tagging_DA import seal_syntax, verify_mwe_constituents
    from nlp_module.NLP_stanza_toolkit import K_BEST, syntax_token_records

    reports, backends, unique = [], [], {}
    tokens = syntax_token_records(text, seed['trees'][0])
    for constraints, plan in branches:
        result = seed
        if constraints:
            if parser is None:
                raise ValueError('Joint DA requires the original constrained parser')
            result = parser.parse_constrained(text, constraints)
            diag = result['diagnostics']
            generation = diag.get('mwe_constraint_generation', {})
            if (diag.get('gold_annotations_used') is not False or diag.get('training_filters_applied') is not False
                    or diag.get('parser_identity') != seed['diagnostics']['parser_identity']
                    or generation.get('constraints') != constraints
                    or generation.get('parser_constraint_info', {}).get('fallback_used') is not False):
                raise ValueError('Blind joint DA did not enforce the requested boundaries')
            if not result['trees'] or any(t['spans'] != seed['trees'][0]['spans'] for t in result['trees']):
                raise ValueError('Joint DA needs trees on the original token boundaries')
            verify_mwe_constituents(result['trees'], constraints, tokens)
        reports.append(dict(constraints=constraints, parser_called=bool(constraints),
                            returned_trees=len(result['trees']), plan_sha256=plan['sha256']))
        backends.append(result['backend_sha256'])
        for tree in result['trees']:
            token = key([tree['node'], tree['spans'], tree['basic_deprels'], tree['edges']])
            if token not in unique or tree['parse_score'] > unique[token][0]['parse_score']:
                unique[token] = tree, plan

    ranked = sorted(unique.values(), key=lambda item: item[0]['parse_score'], reverse=True)[:K_BEST]
    trees = [dict(t, tree_id=i) for i, (t, _) in enumerate(ranked, 1)]
    plans = {i: p for i, (_, p) in enumerate(ranked, 1)}
    syntax = dict(seed, trees=trees, backend_sha256=digest(backends))
    result = seal_syntax(text, syntax, None, tree_plans=plans, generation=dict(concept_branches=reports))
    result['diagnostics']['blind_concept_da'] = dict(
        seed_trees=len(seed['trees']), branches=reports, seed_ne_bios=sorted(eligible),
        gold_annotations_used=False)
    return result
