"""Post-Matching NER Sequence Selection. DA sees individual survivors, not group decisions."""
from collections import defaultdict


def record_ne_checks(ner, report):
    """Keep rank membership and individual 3a/3b results. Do not veto peers before DA."""
    lexical = {tuple(row['span']) for row in report['details']['candidates']
               if row.get('lexical_overlap')}
    grammar = {tuple(row['span']) for row in report['details']['removed']}
    active = report['active_centres']
    spans = defaultdict(set)
    checks = []
    for entity in ner['entities']:  # Already projected to the task ROC.
        a, b, tag = entity['start'], entity['end'], entity['type']
        if (a, b) in lexical:
            continue
        bio = f'{a}:{b}'
        if (a, b) in grammar:
            failure = 'grammar'
        elif 'NE:' + tag not in active.get(bio, ()):
            failure = 'constituent'
        else:
            failure = None
            spans[bio].add(tag)
        checks.append(dict(bio=bio, tag=tag, ranks=entity['candidate_ranks'], failure=failure))
    return dict(report, ne_checks=checks, matching_ne_spans={b: sorted(ts) for b, ts in spans.items()})


def sequence_inputs(report):
    """Project surviving mentions to their native ranks after DA and article alignment."""
    aligned = report.get('article_bios', {})
    groups = defaultdict(set)
    for check in report['ne_checks']:
        bio = aligned.get(check['bio'], check['bio'])
        tag = check['tag']
        if check['failure'] or tag not in report['matching_ne_spans'].get(bio, ()):
            continue
        for rank in check['ranks']:
            groups[rank].add((bio, tag))
    # Equal projections require only one matching pass, even if failures differ.
    paths = defaultdict(list)
    for rank, members in sorted(groups.items()):
        paths[tuple(sorted(members))].append(rank)
    return paths


def _matched_ne(candidates):
    """Only a threshold-passing R with this NE centre counts, even if it later loses priority."""
    matched = set()
    for row in candidates:
        a, b = row['span']
        for hit in row['active_matches']:
            base = hit['concept_request']['base']
            if base['kind'] == 'NER':
                matched.add((f'{a}:{b}', base['value']))
    return matched


def _resolve_conflicts(accepted, scores, resolve):
    """Only surviving NE predictions of a higher-ranked group can veto a group."""
    def best_rank(group):
        ranks, _ = group
        return min((-scores[rank], rank) for rank in ranks)

    kept, prior = [], []
    for ranks, answer in sorted(accepted, key=best_rank):
        # MAX/EXT may remove the only conflict between two groups.
        candidates = resolve(answer['terminal_candidates'])
        answer['terminal_candidates'] = candidates
        current = []
        for row in candidates:
            if not row['labels'] or not _matched_ne([row]):
                continue
            current.append((tuple(row['span']), frozenset(row['labels'])))
        if _overlaps_prior(current, prior):
            continue
        prior.extend(current)
        kept.append((ranks, answer))
    return kept


def _overlaps_prior(current, prior):
    for span, labels in current:
        for other, other_labels in prior:
            if span[1] <= other[0] or other[1] <= span[0]:
                continue
            if span != other or labels.isdisjoint(other_labels):
                return True
    return False


def _merge_answers(accepted):
    """Combine matching reports for compatible paths without duplicating hits."""
    result = accepted[0][1]
    candidates, phases, rounds, unmatched = {}, [], [], set()
    for ranks, answer in accepted:
        for row in answer['terminal_candidates']:
            slot = (tuple(row['span']), tuple(row['labels']), row.get('centre_route'),
                    row['active_layer'], row['recognition_channel'])
            if slot not in candidates:
                candidates[slot] = dict(row, active_matches=[])
            hits = candidates[slot]['active_matches']
            for hit in row['active_matches']:
                if hit not in hits:
                    hits.append(hit)
        phases.extend(dict(p, ner_ranks=ranks) for p in answer['stage_audit']['phases'])
        rounds.extend(dict(r, ner_ranks=ranks) for r in answer['request_rounds'])
        unmatched.update(map(tuple, answer['unmatched_spans']))
    result['stage_audit']['phases'] = phases
    result['request_rounds'] = rounds
    result['unmatched_spans'] = [list(p) for p in sorted(unmatched - {k[0] for k in candidates})]
    result['terminal_candidates'] = list(candidates.values())
    return result


def select_sequences(ner, report, matches, lexical_only, resolve):
    """Decide eligibility only after matching, then resolve competing whole paths."""
    failures = defaultdict(list)
    for check in report['ne_checks']:
        if check['failure']:
            for rank in check['ranks']:
                failures[rank].append((check['bio'], check['tag'], check['failure']))

    accepted = []
    for members, ranks, answer in matches:
        matched = _matched_ne(answer['terminal_candidates'])
        missing = [(bio, tag, 'no_rule') for bio, tag in members if (bio, tag) not in matched]
        eligible = []
        for rank in ranks:
            if missing:
                failures[rank].extend(missing)
            if rank not in failures:
                eligible.append(rank)
        if eligible:
            accepted.append((eligible, answer))
    rejected = [dict(rank=r, failed=sorted(errors)) for r, errors in failures.items()]

    passed = []
    for ranks, _ in accepted:
        passed.extend(ranks)
    passed.sort()
    if len(accepted) > 1:
        scores = {c['rank']: c['native_score'] for c in ner['candidates']}
        accepted = _resolve_conflicts(accepted, scores, resolve)

    kept = []
    for ranks, _ in accepted:
        kept.extend(ranks)
    conflict = len(kept) < len(passed)
    if not accepted:
        result = lexical_only()
    elif len(accepted) == 1:
        result = accepted[0][1]
    else:
        result = _merge_answers(accepted)
    result['stage_audit']['ner_groups'] = dict(
        matched=passed, bio_conflict=conflict, kept=sorted(kept),
        rejected=sorted(rejected, key=lambda r:r['rank']),
        lost_by_score=sorted(set(passed) - set(kept)))
    return result
