"""Read-only reasoning orchestration and post-reasoning evaluation.

Reference annotations are used only for scoring, never for matching or routing.
Training MC and Reasoning share S generation and matching. Historical non-staged SF execution is no longer supported.
"""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from knowledge_base.Services_read import validate_model as validate_current_model
from nlp_module.NLP_stanza_toolkit import (
    MATCH_BOUNDARY_POLICY,
    SENTENCE_INPUT_POLICY,
    ner_text,
    project_sentence_row,
    strip_terminal_punctuation,
)
from reasoning_stage.reasoning_settings import NER_TOP_K, NER_SCORE_DIFF_THRESHOLD

from nlp_module.BIO_tagging_DA import align_weather_articles, bio_tagging_da
from .ner_conflict_resolution import record_ne_checks
from nlp_module.constituency_tree import blind_ptb_candidates, constituency_trees, index_constituents
from nlp_module.NLP_stanza_toolkit import time_spans
from nlp_module.universal_dependency import nlp_module_ud
from .grammaticality_check import POLICY as BOUNDARY_POLICY, grammaticality_check
from .identify_candidate_entities import (
    add_graph_centres, contested_spans, graph_candidates, identify_candidate_entities,
)
from .ner_constituent_compliance_check import ne_constituent_compliance_check


def boundary_report(text, trees, candidates, *, constituents=None, decode=None, prepared=None, parser=None):
    """Run GVC first; only admitted original CTs supply constituent details."""
    spans, ct = prepared if prepared is not None else constituency_trees(text, trees, constituents, decode)
    pool = dict(sorted(candidates.items()))
    analyses = index_constituents(spans, ct, pool)
    temporal = time_spans(text)
    contested = contested_spans(pool)
    rows = [dict(span=p, concepts=sorted(concepts), contested=p in contested)
            for p, concepts in pool.items()]
    result = grammaticality_check(text, spans, analyses, rows, trees, parser, temporal)
    admitted = [analyses[rank - 1] for rank in result['admitted_ct']]
    ne_constituent_compliance_check(rows, admitted, temporal)
    result['kept'] = [row['span'] for row in rows if row['kept']]
    active, winners, boundaries = {}, {}, []
    for row in rows:
        a, b = row['span']
        bio = f'{a}:{b}'
        boundaries.append(dict(bio=bio, contested=row['contested'], kept=row['kept']))
        if row['kept']:
            active[bio] = sorted({centre for _, _, centre in row['active_concepts']})
            winners[bio] = ['no_deletion_veto' if row['contested'] else 'uncontested']
    return dict(policy=BOUNDARY_POLICY, matching_policy=MATCH_BOUNDARY_POLICY,
                winners=winners, candidate_bios=[r['bio'] for r in boundaries], active_centres=active,
                boundaries=boundaries, constituency_trees_generated=len(ct),
                constituency_trees_voted=len(admitted), details=result,
                reference_labels_used=False)


def matching_boundary_report(text, trees, graphs, ner, schema, *, task=None, decode=None,
                             constituents=None, parser=None):
    """Check graph centres and endpoints with the same CT checks as blind Reasoning."""
    pool = identify_candidate_entities(text, schema, (ner or {}).get('span_types', {}))
    add_graph_centres(pool, graph_candidates(graphs))
    return boundary_report(text, trees, pool, constituents=constituents, decode=decode, parser=parser)


def select_concept_bios(text, syntax, resources, task, ner, parser, *, raw_trees=None):
    """All SNIPS tasks check candidates against the original syntax before DA."""
    diag = syntax.get('diagnostics', {})
    if 'blind_concept_da' in diag or diag.get('gold_annotations_used') or diag.get('training_filters_applied'):
        raise ValueError('Boundary checks require the original blind seed syntax')
    if 'weather_duration_targets' in ner['provider']:
        raise ValueError('Boundary checks require the original blind NE view')
    trees = raw_trees or syntax['trees']
    prepared = constituency_trees(text, trees, getattr(parser, 'boundary_constituents', None),
                                  lambda tagged: blind_ptb_candidates(tagged, parser))
    pool = identify_candidate_entities(text, resources['schema'], ner['span_types'])
    report = boundary_report(text, trees, pool, prepared=prepared, parser=parser)
    return dict(ner, blind_role_vote=record_ne_checks(ner, report))


def infer_sf_syntax(text, model, syntax_trees, *, builder_version, ner=None, ner_provider=None,
                    parser=None, _return_syntax=False):
    """Blind whole-sentence Concept recognition followed by shared rule matching.

Syntax trees contain all parser candidates with their OWN POS/dependencies.
Terminal outputs compete at equal spans by feature count.
After matching, MAX and EXT predictions compete together by character span.
Only a strictly longer, retained lexical prediction suppresses a shorter overlapping one.
No gold slot annotations or training-tree filtering are accepted here.
"""
    if not isinstance(text, str) or not builder_version:
        raise ValueError('Inference accepts text and explicit builder provenance only')
    validate_current_model(model)
    if model['status'] == 'no_rstar':
        return dict(status='unavailable', reason='no_rstar')
    with _blind_session(model) as predict:
        return predict(text, syntax_trees, ner=ner, ner_provider=ner_provider, parser=parser,
                       _return_syntax=_return_syntax)


@contextmanager
def _blind_session(model):
    """Reuse the frozen rule index; discard all sentence-specific details after each call."""
    from reasoning_stage.service_request_matching import complete_matching_session
    from rule_set_optimization.remove_hallucination_rules import static_matching_cache, sentence_matching_cache
    with static_matching_cache(trusted=True), complete_matching_session(model['resources']) as match:
        @sentence_matching_cache()
        def predict(text, syntax, *, ner=None, ner_provider=None, parser=None, _return_syntax=False,
                    requests=None):
            session = partial(match, requests=requests) if requests is not None else match
            return _blind_request(text, model, syntax, ner, ner_provider, parser, _return_syntax, session)
        yield predict


def _blind_request(text, model, syntax_trees, ner, ner_provider, parser, _return_syntax, match):
    from knowledge_base.Services_read import PIPELINE_PROTOCOL
    from nlp_module.NLP_entry import blind_seed
    from nlp_module.named_entity_recognition import SNIPS_REASONING_VIEW, schema_roc
    from reasoning_stage.service_request_matching import infer_two_round

    resources = model['resources']
    if resources.get('matching_protocol') != PIPELINE_PROTOCOL:
        raise ValueError('Historical non-staged SF inference was removed; use a current staged model')
    source, text = text, strip_terminal_punctuation(text)
    syntax, ner = blind_seed(text, model, syntax_trees, ner, ner_provider, parser,
                             source_text=source if schema_roc(resources['schema']) is not None else text)
    if (ner or {}).get('protocol') == SNIPS_REASONING_VIEW:
        ner = select_concept_bios(text, syntax, resources, model.get('task'), ner, parser,
                                  raw_trees=syntax_trees['trees'])
        if model.get('task') == 'GetWeather':
            ner = align_weather_articles(text, ner)
    instructions = bio_tagging_da(text, syntax, model, ner)
    syntax = nlp_module_ud(text, syntax, ner, instructions, parser)
    result = infer_two_round(text, resources, syntax, ner=ner, session=match)
    answer = dict(result=result, model_resources_sha256=model['resources_sha256'])
    if _return_syntax:
        answer['_syntax'] = syntax
    return answer


PROTOCOL = 'reasoning-metrics-sklearn-strict-span-sentence-acc-v4'


def reference_rows(data, *, allow_multi_intent=False):
    """Validate original offsets before projecting references onto the blind sentence prefix."""
    if isinstance(data, dict):
        if 'rasa_nlu_data' in data:
            data = data['rasa_nlu_data']['common_examples']
        elif set(data) == {'rows'}:
            data = data['rows']
        elif {'text', 'intent', 'entities'} <= set(data):
            data = [data]
        else:
            raise ValueError('Expected reference rows or Rasa common_examples')
    if not isinstance(data, list):
        raise ValueError('Reference rows must be a list')
    rows, seen = [], set()
    for position, raw in enumerate(data):
        if not isinstance(raw, dict) or not {'text', 'intent', 'entities'} <= set(raw):
            raise ValueError('Each reference needs text, intent and entities')
        row = deepcopy(raw)
        index = row.setdefault('dataset_index', position)
        if type(index) is not int or index < 0 or index in seen:
            raise ValueError('Reference indices must be unique nonnegative integers')
        seen.add(index)
        if not isinstance(row['text'], str) or not row['text'].strip():
            raise ValueError('Reference text must be nonempty')
        if (not isinstance(row['intent'], str) or not row['intent'].strip() or
                (not allow_multi_intent and '#' in row['intent']) or
                any(not i for i in row['intent'].split('#'))):
            raise ValueError('Expected valid original intent metadata')
        if not isinstance(row['entities'], list):
            raise ValueError('Reference entities must be a list')
        for entity in row['entities']:
            if not isinstance(entity, dict) or not {'start', 'end', 'entity'} <= set(entity):
                raise ValueError('Reference slots need start, end and entity')
            _slot(row['text'], [entity['start'], entity['end']], entity['entity'])
        rows.append(project_sentence_row(row))
    return rows


def _slot(text, span, label):
    if (not isinstance(span, (list, tuple)) or len(span) != 2 or
            any(type(n) is not int for n in span) or not 0 <= span[0] < span[1] <= len(text) or
            not isinstance(label, str) or not label.strip()):
        raise ValueError('Invalid slot span or label')
    return (span[0], span[1], label)


def _slot_metrics(cases):
    """One row per sentence; one column per distinct (start, end, label)."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    from sklearn.preprocessing import MultiLabelBinarizer

    gold, predicted, completed = zip(*cases)
    # Include prediction-only slots: otherwise the encoder would discard false positives.
    encoder = MultiLabelBinarizer(sparse_output=True).fit(gold + predicted)
    if len(encoder.classes_) > 1:
        actual, guesses = encoder.transform(gold), encoder.transform(predicted)
        average = 'micro'
    else:
        # With zero or one possible slot, score presence only, never true negatives.
        actual, guesses = list(map(bool, gold)), list(map(bool, predicted))
        average = 'binary'
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, guesses, average=average, zero_division=0)
    # Failed sentences count in the denominator, even when the reference is empty.
    exact = accuracy_score(actual, guesses, normalize=False, sample_weight=list(map(int, completed)))
    tp = sum(len(g & p) for g, p, _ in cases)
    return dict(tp=tp, fp=sum(map(len, predicted)) - tp, fn=sum(map(len, gold)) - tp,
                acc=float(exact) / len(cases), precision=float(precision),
                recall=float(recall), f1=float(f1))


def _slot_rows(slots, text):
    return [dict(start=start, end=end, label=label, value=text[start:end])
            for start, end, label in sorted(slots)]


def model_test_rows(data, task):
    """Explicit Task evaluation scope, not an end-to-end intent prediction."""
    from learning_stage.concept_identification import task_name
    rows = reference_rows(data, allow_multi_intent=True)
    return [r for r in rows if task_name(r['intent']) == task]


@contextmanager
def _evaluation_setup(model, texts):
    """Reuse the preflight worker for NER once the model has been checked."""
    from concurrent.futures import ThreadPoolExecutor
    from knowledge_base.Services_read import digest
    from learning_stage.parallelism import parallel_nlp
    from nlp_module.NLP_stanza_toolkit import sutime_batch

    def preflight():
        from sklearn import __version__
        validate_current_model(model)
        return digest(model), __version__

    if texts and parallel_nlp():
        with ThreadPoolExecutor(1) as pool:
            checked = pool.submit(preflight)
            with sutime_batch(texts):
                yield checked.result(), pool
    else:
        checked = preflight()
        with sutime_batch(texts):
            yield checked, None


def debug_details(value):
    """Omit internal checksums and hash-based IDs without changing the live model or parser data."""
    if isinstance(value, dict):
        fields = {}
        for name, item in value.items():
            if name in ('rule_id', 'analysis_id', 'sha256') or str(name).endswith('_sha256'):
                continue
            fields[name] = debug_details(item)
        return fields
    if isinstance(value, (list, tuple)):
        return [debug_details(item) for item in value]
    return value


def reason_model_dataset(data, model, *, syntax_by_index=None, ner_by_index=None,
                          parser=None, ner_provider=None, on_result=None,
                          details_directory=None, on_nlp=None, summarize_predictions=None, summarize_requests=None):
    """One formal model: blind matching first, full-span reference scoring second.

    SF Task/intent is explicitly supplied by the selected model, not inferred.
    No gold annotation or HSA filter enters the parser, NER, request or matcher.
    Both standalone reasoning and post-Learning evaluation call this function.
    """
    from nlp_module.named_entity_recognition import schema_roc
    rows = model_test_rows(data, model['task'])
    snips = schema_roc((model.get('resources') or {}).get('schema')) is not None
    texts = [row['text'] for row in rows] if snips and model['status'] == 'available' else []
    with _evaluation_setup(model, texts) as ((original, version), ner_pool):
        return _evaluate_rows(rows, model, snips, original, version, syntax_by_index, ner_by_index,
                              parser, ner_provider, on_result, details_directory, on_nlp,
                              summarize_predictions, summarize_requests, ner_pool)


def _evaluate_rows(rows, model, snips, original, sklearn_version, syntax_by_index, ner_by_index,
                   parser, ner_provider, on_result, details_directory, on_nlp,
                   summarize_predictions, summarize_requests, ner_pool=None):
    import time
    from rule_set_optimization.loss_calculation import STRICT_SPAN_POLICY
    from knowledge_base.Services_read import digest
    from nlp_module.named_entity_recognition import SNIPS_REASONING_POLICY
    common = dict(protocol='current-single-model-reasoning-v1', task=model['task'],
        metrics_protocol=PROTOCOL,
        model_sha256=original, test_sentence_count=len(rows),
        scope='explicit_SF_Task_not_end_to_end',
        definitions=dict(sentence_input_policy=SENTENCE_INPUT_POLICY,
            default_sentence_ne=SNIPS_REASONING_POLICY if snips else 'Top-100 native paths; PF >= 0.1 then greedy non-overlap',
            **({'blind_boundary_policy':BOUNDARY_POLICY,
                'blind_ner_top_k':NER_TOP_K,
                'ner_score_diff_threshold':NER_SCORE_DIFF_THRESHOLD} if snips else {}),
            **({'blind_ner_groups':'post-match-max-ext-first-then-descending-direct-conflicts'}
               if snips else {}),
            reference_labels_used_for_prediction=False,
            reference_spans_used_for_prediction=False, annotation_filtered_trees=False,
            identity='dataset_index + [start,end) + full label',
            metric_backend=dict(library='scikit-learn', version=sklearn_version,
                scorer='sklearn.metrics.precision_recall_fscore_support',
                acc_scorer='sklearn.metrics.accuracy_score', matching=STRICT_SPAN_POLICY,
                aggregation='micro', zero_division=0,
                duplicate_predictions='same span and label counted once per sentence'),
            acc='Slot Filling Exact Match: complete sentences with exactly matching slot sets / all sentences; intent excluded',
            historical_revised=('legacy custom non-strict counts; not the primary metrics; '
                'same-span wrong-label counts FP only; no extra FN (SF only)'),
            failed_sentences='kept in coverage; status is partial, never silently dropped'))
    if model['status'] != 'available' or not rows:
        reason = 'no_rstar' if model['status'] != 'available' else 'no_test'
        return dict(common, state='not_evaluated', evaluation_status=reason,
                    metrics=None, historical_revised_metrics=None, sentences=[])
    indices = {r['dataset_index'] for r in rows}
    if syntax_by_index is not None and not indices <= syntax_by_index.keys():
        raise ValueError('Saved test syntax misses original dataset indices')
    if syntax_by_index is None and parser is None:
        raise ValueError('Supply saved blind test syntax or an explicit parser configuration')
    if ner_by_index is not None and not indices <= ner_by_index.keys():
        raise ValueError('Saved test NER misses original dataset indices')
    if details_directory is not None:
        from pathlib import Path
        from knowledge_base.Services_store import save as write_json
        details_directory = Path(details_directory)
        details_directory.mkdir(parents=True, exist_ok=False)
    started, records = time.perf_counter(), []
    cases, revised_cases = [], []
    states = Counter()
    with _blind_session(model) as predict:
        for row in rows:
            index, text = row['dataset_index'], row['text']
            stamp = time.perf_counter()
            syntax = annotation = None
            answer = None
            active_provider = ner_provider
            try:
                source = ner_text(row) if snips else text
                pending = None
                if (ner_pool is not None and active_provider is not None
                        and syntax_by_index is None and ner_by_index is None):
                    pending = ner_pool.submit(active_provider, source)
                syntax = (syntax_by_index[index] if syntax_by_index is not None else parser.parse(text))
                from nlp_module.NLP_stanza_toolkit import validate_sentence_syntax
                validate_sentence_syntax(text, syntax)
                from nlp_module.BIO_tagging_DA import prepare_blind_syntax, model_vocabulary
                if not model['resources'].get('reasoning_concept_da'):
                    syntax=prepare_blind_syntax(text,syntax,model_vocabulary(model),parser=parser)
                from nlp_module.named_entity_recognition import reasoning_provider_for
                if ner_by_index is None and active_provider is None:
                    active_provider = reasoning_provider_for(model['resources']['schema'])
                if ner_by_index is not None:
                    annotation = ner_by_index[index]
                elif pending is not None:
                    annotation = pending.result()
                else:
                    annotation = active_provider(source)
                capture = {'requests': []} if summarize_requests is not None else {}
                answer = predict(source, syntax, ner=annotation, parser=parser, _return_syntax=True, **capture)
                syntax=answer.pop('_syntax',syntax)
                predicted = {_slot(text, p['span'], label) for p in answer['result']['predictions']
                             for label in p['labels']}
                status = 'complete'
            except Exception as exc:
                # Retain the underlying failure so the entry point can report its cause.
                status, predicted = 'failed', set()
                answer = dict(status='failed', error_type=type(exc).__name__, error=str(exc))
            if status == 'complete' and on_nlp is not None:
                on_nlp(index, text, annotation, syntax, parser.gvc)
            # The reference is first read for scoring here, after blind matching.
            gold = {_slot(text, [a['start'], a['end']], a['entity']) for a in row['entities']}
            matched, wrong, missing = predicted & gold, predicted - gold, gold - predicted
            case = (gold, predicted, status == 'complete')
            cases.append(case)
            metrics = _slot_metrics([case])
            # Legacy comparison counts a wrong label on the same span as FP only.
            predicted_spans = {p[:2] for p in predicted}
            ignored = {g for g in missing if g[:2] in predicted_spans}
            revised = (gold - ignored, predicted, status == 'complete') if ignored else case
            revised_cases.append(revised)
            historical_metrics = _slot_metrics([revised]) if ignored else metrics.copy()
            states[status] += 1
            def slots(values):
                return _slot_rows(values, text)
            record = dict(dataset_index=index, text=text, reference=deepcopy(row),
                status=status,
                predicted=slots(predicted), true_positives=slots(matched),
                false_positives=slots(wrong), false_negatives=slots(missing),
                metrics=metrics, historical_revised_metrics=historical_metrics,
                seconds=time.perf_counter()-stamp)
            if details_directory is None and summarize_predictions is None:
                # Preserve the existing public API's independent details snapshots.
                record.update(inference=answer, syntax=deepcopy(syntax), ner=deepcopy(annotation))
            if details_directory is not None:
                # Serialize this sentence before releasing its trees/NE/MC details.
                # The result keeps file references, not all sentences' object graphs.
                path = details_directory / f'{index}.json'
                details = dict(record, inference=answer, syntax=syntax, ner=annotation)
                write_json(path, debug_details(details), indent=None)
                record.update(details_file=str(path.resolve()),
                              ne_selection=deepcopy((syntax or {}).get('diagnostics', {}).get('blind_role_vote')))
            if status != 'complete':
                record['error_type'] = answer['error_type']
                record['error'] = answer['error']
            elif summarize_predictions is not None:
                active = summarize_predictions(answer, model['resources']['rules'])
                for slot in record['predicted']:
                    slot['services'] = active[slot['start'], slot['end'], slot['label']]
            if status == 'complete' and summarize_requests is not None:
                record['requests'] = summarize_requests(text, capture['requests'], model['resources']['rules'])
            records.append(record)
            if on_result is not None:
                on_result(deepcopy(record))
            del answer, syntax, annotation
    if digest(model) != original:
        raise ValueError('Reasoning changed the frozen learned model')
    metrics, historical_metrics = _slot_metrics(cases), _slot_metrics(revised_cases)
    return dict(common, state='partial' if any(s != 'complete' for s in states) else 'complete',
        evaluation_status='evaluated', metrics=metrics,
        historical_revised_metrics=historical_metrics, sentences=records,
        status_counts=dict(states), seconds=time.perf_counter()-started)


def format_model_metrics(result):
    """Summarize the slot and sentence metrics for a Reasoning run."""
    lines = [f"Task: {result['task']}", f"Scope: {result['scope']}",
             f"Test sentences: {result['test_sentence_count']}"]
    if result['evaluation_status'] != 'evaluated':
        reason = 'No eligible R*' if result['evaluation_status'] == 'no_rstar' else 'No test data'
        lines.append(f'Not evaluated: {reason}.')
        return '\n'.join(lines) + '\n'

    definitions = result.get('definitions', {})
    backend = definitions.get('metric_backend')
    title = 'Exact span and label'
    if backend:
        if backend.get('matching') == 'same-label-same-end-single-leading-the-v1':
            title = 'Span and label allowing one leading "the"'
        lines.append(f"Scoring: {backend.get('library', '')} {backend['version']}, "
                     f"{backend['scorer']}, micro average, zero division = 0.")
        if backend.get('acc_scorer'):
            lines.append(f"Accuracy: {backend['acc_scorer']}, exact slot match per sentence, "
                         "excluding intent. Failed sentences count as incorrect.")
    lines.append(f"{title}: {result['metrics']}")
    lines.append(f"Legacy metrics (same-span label errors count as FP only): {result['historical_revised_metrics']}")
    if not backend or not backend.get('acc_scorer'):
        lines.append('Slot accuracy: ' + definitions.get('acc', 'TP/(TP+FP+FN)'))
    lines.append(f"Status: {result['state']}; sentence counts: {result['status_counts']}")
    return '\n'.join(lines) + '\n'
