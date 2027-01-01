"""Loss Calculation: score per-sentence omissions, conflicts and contradictions."""

from knowledge_base.Services_read import digest
from knowledge_base.Services_store import PackedAudit


LOSS_ORDER = ('omission', 'contradiction', 'conflict')
OPTIMIZATION_ORDER = ('c_old', 'c_utterance', 'missing_output_count')
# Preserve the saved-artifact identifier; no parent/child loss is computed.
LOSS_POLICY = 'joint-terminal-competition-with-childless-complex-check-v3'
STRICT_SPAN_POLICY = 'strict_span_and_full_label'


def merge_sentences(sentences, rules):
    rows, errors_by_source, omissions = [], [], []
    for sentence in sentences:
        rows.extend(sentence['states'])
        errors_by_source.extend(sentence['attributed_errors'])
        omissions.extend(sentence['omission_causes'])
    parts = {k: sum(r['loss_components'][k] for r in rows) for k in LOSS_ORDER}
    errors = parts['conflict'] + parts['contradiction']
    return dict(protocol=LOSS_POLICY, attribution_policy=LOSS_POLICY, states=rows, utterance_states=rows,
        attributed_errors=errors_by_source,
        terminal_loss_components=parts,
        repair_states=PackedAudit.concatenate(s['repair_states'] for s in sentences),
        omission_causes=omissions,
        loss_components=parts, channel_loss={scope: dict(parts) for scope in ('old', 'utterance')},
        m=parts['omission'], missing_output_count=parts['omission'], c_old=errors, c_utterance=errors,
        L=sum(parts.values()), rule_count=len(rules),
        terminal_metrics={k: sum(s[k] for s in sentences) for k in ('tp', 'fp', 'fn')})


def terminal_states(refs, index, expected, outputs, matches):
    gold = refs.gold[index]
    predicted = set()
    for span, labels in outputs.items():
        predicted.update((*span, label) for label in labels)
    missing = gold - predicted
    rows, causes = [], []
    for span in sorted(set(expected) | set(outputs)):
        pred, truth = outputs[span], expected[span]
        sources, omitted = set(), set()
        missing_labels = []
        for label in sorted(truth):
            identity = (*span, label)
            label_sources = refs.sources[index, identity]
            sources.update(label_sources)
            if identity not in missing:
                continue
            missing_labels.append(label)
            omitted.update(label_sources)
            for source in sorted(label_sources):
                causes.append(dict(label=label, span=list(span), cause='regular',
                                   source=source, dataset_index=index))
        hits = matches[span]
        wrong = sorted(pred - truth)
        parts = dict(omission=len(missing_labels), conflict=len(wrong) if truth else 0,
                     contradiction=0 if truth else len(wrong))
        rows.append(dict(source='FINAL:' + digest([index, span])[:24], dataset_index=index,
            target_kind='regular', span=list(span), source_ids=sorted(sources), expected=sorted(truth),
            predicted=sorted(pred), matches=hits, omitted_sources=sorted(omitted),
            discovery_sources=sorted(omitted), omitted_targets=missing_labels,
            omission_sources=sorted(omitted), correct_targets=sorted(pred & truth), wrong_targets=wrong,
            conflict_targets=wrong.copy() if truth else [], contradiction_targets=[] if truth else wrong.copy(),
            loss_components=parts, missing_output_count=len(missing_labels)))
    return rows, causes, dict(tp=len(predicted & gold), fp=len(predicted - gold), fn=len(missing))


def calculate_loss(checked, rules, *, annotated):
    """Aggregate the results of final model checking without running the matcher."""
    state = merge_sentences(checked, rules)
    if annotated:
        state['span_scoring'] = dict(policy=STRICT_SPAN_POLICY, strict=dict(state['terminal_metrics']))
    return state
