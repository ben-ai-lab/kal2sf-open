#!/usr/bin/env python3
"""Run blind Reasoning for one SNIPS task using a completed zero-loss Learning run."""
from collections import defaultdict
import json
import logging
from pathlib import Path
import sys
import time
if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo_experiments.run_learning import (
    DEFAULT_TASK, TASKS, Progress, add_data_flags, condition_text, elapsed, learning_directory,
    parse_task, service_entries, service_text,
)
from knowledge_base.KB_settings import OUTPUT_ROOT
from knowledge_base.Services_read import load as read_json, load_learning_model
from knowledge_base.Services_store import save as write_json, stage_output
from learning_stage.Learning_entry import dataset_directory
from reasoning_stage import reasoning_settings
from nlp_module.NLP_entry import cached_parser, CachedNER, nlp_outputs, parser_config
from nlp_module.named_entity_recognition import reasoning_decoder_for
import argparse


def select_snips_run(task, directory, learning_root, *, data='denoised'):
    task = parse_task(task) if task else None
    expected = 'supplementing' if data == 'supplementing' else 'denoised'
    directory = (directory or learning_directory(learning_root, task or DEFAULT_TASK, expected)).resolve()
    report = directory / 'learning_result.json'
    if not report.is_file():
        raise FileNotFoundError(f'No learning_result.json at {directory}. Run Learning first or specify --learning-run.')
    summary = read_json(report)
    name = parse_task(summary['task'])
    if task and task != name:
        raise ValueError(f'--task specifies {task}, but the Learning run is for {name}')
    if not summary['eligible_Rstar'] or summary['final']['L']:
        raise ValueError(f"{name}: no eligible R* (Loss={summary['final']['L']})")
    training_data = summary.get('training_data')
    if training_data != expected:
        raise ValueError(f'--{data}-data requires {expected} Learning; {directory} uses {training_data!r}. Run Learning again.')

    for filename in ('model.json', 'ROC.json', 'MAX.json', 'EXT.json'):
        if not (directory / filename).is_file():
            raise FileNotFoundError(f'Missing {filename} in {directory}. Run Learning again.')
    model = load_learning_model(directory)
    if model['task'] != name:
        raise ValueError(f"Expected a model for {name}, got {model['task']}")
    if model['status'] != 'available' or model['final_metrics']['L'] != 0:
        raise ValueError(f'{name}: no eligible R* for this Learning run')
    if 'resources_sha256' in summary:
        matches = summary['resources_sha256'] == model['resources_sha256']
    else:
        matches = summary['services'] == service_entries(model['resources']['rules'])
    if not matches:
        raise ValueError(f'Model does not match {report}. Run Learning again.')
    return directory, model


def prediction_services(answer, services):
    """Associate only the winning Service Rules with their exact output span and label."""
    active = defaultdict(set)
    for item in answer['result']['predictions']:
        for hit in item['active_matches']:
            label = services[hit['rule_id']]['target']
            if label in item['labels']:
                active[(*item['span'], label)].add(hit['rule_id'])
    return {key: sorted(service_text(services[rid]) for rid in ids) for key, ids in active.items()}


def request_report(text, pairs, services):
    requests = []
    for (a, b, kind, value, dep), ids in pairs:
        name = json.dumps(text[a:b], ensure_ascii=False)
        condition = condition_text(dict(kind=kind, value=value), [dep] if dep else [])
        request = f'x = {name} ∧ x.BIO = [{a}, {b}] ∧ {condition}'
        requests.append(dict(request=request, services=[service_text(services[rid]) for rid in ids]))
    return requests


def _slot(slot):
    return f"{slot['value']} [{slot['start']},{slot['end']}) → {slot['label']}"


def score_line(metrics):
    return (f"Precision {metrics['precision']:.2%} | Recall {metrics['recall']:.2%} | "
            f"F1 {metrics['f1']:.2%} | Acc {metrics['acc']:.2%}")


def reasoning_report(directory, result):
    metrics = result['metrics']
    rows = []
    for record in result['sentences']:
        reference = [dict(start=e['start'], end=e['end'], label=e['entity'],
                          value=record['text'][e['start']:e['end']]) for e in record['reference']['entities']]
        rows.append(dict(dataset_index=record['dataset_index'], text=record['text'],
                         reference=reference, predicted=record['predicted'], requests=record['requests'],
                         false_positives=record['false_positives'], false_negatives=record['false_negatives']))
    write_json(directory/'results.json', dict(task=result['task'], test_sentence_count=len(rows),
                                       data=result.get('data', 'denoised'),
                                       metrics=metrics, sentences=rows))
    with (directory/'requests.txt').open('w', encoding='utf-8') as stream:
        print(f"{result['task']} | {len(rows)} sentences | TP {metrics['tp']} | "
              f"FP {metrics['fp']} | FN {metrics['fn']}", file=stream)
        print(score_line(metrics), file=stream)
        for row in rows:
            print(f"\n#{row['dataset_index']:03d}  {row['text']}", file=stream)
            print('Gold: ' + ('; '.join(map(_slot, row['reference'])) or '∅'), file=stream)
            wrong = {(s['start'], s['end'], s['label']) for s in row['false_positives']}
            for slot in row['predicted']:
                tag = 'FP' if (slot['start'], slot['end'], slot['label']) in wrong else 'TP'
                print(f"  {tag}  {_slot(slot)}", file=stream)
            for slot in row['false_negatives']:
                print(f"  FN  {_slot(slot)}", file=stream)
            for entry in row['requests']:
                print('\nRequest: ' + entry['request'], file=stream)
                for service in entry['services'] or ['None']:
                    print('Service Rule: ' + service, file=stream)


def run_snips_reasoning(task=None, learning_run=None, sentences=None, output=None, *, debug=False, data='denoised'):
    started = time.perf_counter()
    logging.getLogger('stanza').setLevel(logging.WARNING)
    from reasoning_stage.Reasoning_entry import debug_details, reason_model_dataset
    from nlp_module.NLP_stanza_toolkit import require_stanza
    root = (output or OUTPUT_ROOT).resolve()
    directory, model = select_snips_run(task, learning_run, root, data=data)
    task=model['task']
    validation_root = dataset_directory('original' if data == 'original' else 'denoised', task)
    path = validation_root / f'validate_{task}.json'
    rows=read_json(path)['rasa_nlu_data']['common_examples']
    if not rows or any(r['intent']!=task for r in rows):
        raise ValueError(f'Validation data is empty or contains tasks other than {task}')
    if sentences is not None and not 1 <= sentences <= len(rows):
        raise ValueError(f'--sentences must be between 1 and {len(rows)}')
    rows=rows[:sentences]
    config = parser_config()
    dest = root / task / ('reasoning' if data == 'denoised' else f'reasoning_{data}')
    print(f'Learning: {directory} | Validation: {path}', flush=True)
    # SNIPSRankedNER uses the current pinned provider. No training DA or LLM is used.
    from nlp_module.named_entity_recognition import reasoning_identity, schema_roc
    if schema_roc(model['resources']['schema']) is None:
        raise ValueError('Reasoning requires a model with a SNIPS ROC')
    print(f"Reasoning Stage (Model Checking) | {task} | {len(rows):,} utterances | "
          f"{len(model['resources']['rules']):,} Service Rules", flush=True)
    print('  (1) NLP Module -> (2) Identify Candidate Entities')
    print('  (3a) Grammaticality Check -> (3b) NE-Constituent Compliance Check')
    print('  BIO tagging, DA -> (4) NLP Module (UD) -> (5) Dependency Conversion')
    print('  Requests + Service Rules -> (6) Matching', flush=True)
    # Import Stanza once before NER and UD can race on its submodule locks.
    require_stanza()
    decoder=reasoning_decoder_for(model['resources']['schema'])
    progress = Progress()
    completed = 0
    progress.update('Validation', completed, len(rows))

    def report(record):
        nonlocal completed
        completed += 1
        if record['status'] != 'complete':
            if sys.stdout.isatty():
                print(flush=True)
            print(f"Validation #{record['dataset_index']} failed: {record.get('error_type')}: "
                  f"{record.get('error')}", file=sys.stderr, flush=True)
        progress.update('Validation', completed, len(rows))

    identity = reasoning_identity(next(iter(model['resources']['schema'].values()))['ner_provider'])
    retired = ('results.txt', 'reasoning_completion.json', 'Stanza.jsonl', 'sentence_nlp_data',
               'debug', 'debug/Stanza.jsonl', 'debug/details.json', 'debug/sentence_nlp_data')
    with stage_output(dest, retired=retired) as staging:
        details = staging/'debug/sentence_nlp_data' if debug else None
        stanza = 'debug/Stanza.jsonl' if debug else None
        with cached_parser(config) as parser, CachedNER(decoder, identity) as provider, \
                nlp_outputs(staging, stanza_name=stanza, ner_settings=reasoning_settings) as write:
            result = reason_model_dataset(rows, model, parser=parser, ner_provider=provider,
                on_result=report, on_nlp=write, details_directory=details,
                summarize_predictions=prediction_services, summarize_requests=request_report)
        if result['state'] != 'complete':
            raise RuntimeError(f'Reasoning failed for one or more sentences. Output not updated: {dest}')
        result['data'] = data
        reasoning_report(staging, result)
        if debug:
            for record in result['sentences']:
                record['details_file'] = str(Path(record['details_file']).relative_to(details.parent.resolve()))
            result['learning_source'] = str(directory)
            result['blind_ne'] = dict(top_k=reasoning_settings.NER_TOP_K,
                                      policy=result['definitions']['blind_boundary_policy'])
            result['blind_ne']['ner_score_diff_threshold'] = result['definitions']['ner_score_diff_threshold']
            write_json(staging/'debug/details.json', debug_details(result))
    metrics = result['metrics']
    print(f"Reasoning complete in {elapsed(started)} | "
          f"TP {metrics['tp']} | FP {metrics['fp']} | FN {metrics['fn']}")
    print(score_line(metrics))
    print(f'Output: {dest}', flush=True)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_flags(parser, reasoning=True)
    parser.add_argument('--task', type=parse_task,
                        help=f"Task name or number (default: {DEFAULT_TASK}). Tasks: {', '.join(TASKS)}.")
    parser.add_argument('--learning-run', type=Path, metavar='DIR',
                        help='Read a completed Learning run from DIR. Infer its task if --task is omitted.')
    parser.add_argument('--sentences', type=int, metavar='N', help='Evaluate the first N validation sentences (default: all).')
    parser.add_argument('--output', type=Path,
                        help='Root for Learning and Reasoning (default: tmp/output); separate reports by mode.')
    parser.add_argument('--debug', action='store_true',
                        help='Add full sentence details, GVC decisions and match details under reasoning/debug/.')
    args = parser.parse_args(argv)
    if args.sentences is not None and args.sentences < 1:
        parser.error('--sentences must be a positive integer')
    if args.task is None and args.learning_run is None:
        args.task = DEFAULT_TASK
    return run_snips_reasoning(args.task, args.learning_run, args.sentences, args.output,
                               debug=args.debug, data=args.data)


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        import traceback
        traceback.print_exception(type(error), error, error.__traceback__)
        print(f'Reasoning stopped: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        sys.exit(1)
