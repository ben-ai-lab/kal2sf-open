#!/usr/bin/env python3
"""Run Learning for one SNIPS task."""

from fractions import Fraction
from pathlib import Path
import json
import sys

if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learning_stage.Learning_entry import (
    learn_sf_prepared, prepare_task, read_prepared, snips_inputs,
    supplemented_inputs,
)
from learning_stage.concept_identification import snips_roc_path
from nlp_module.NLP_entry import NLP_FILES, prepare_snips_nlp, parser_config
from knowledge_base.Services_store import save as write_json, save_learning_knowledge, stage_output
from knowledge_base.KB_settings import OUTPUT_ROOT
from learning_stage.learning_settings import WORKERS, NER_TOP_K, NER_SCORE_DIFF_THRESHOLD
from nlp_module.NLP_settings import STANZA_NLP_CACHE
from knowledge_base.Services_read import code_hash, file_hash
import argparse
import logging
import multiprocessing as mp
import os
import subprocess
import time


def elapsed(started):
    minutes, seconds = divmod(round(time.perf_counter() - started, 1), 60)
    return (f'{int(minutes)}m ' if minutes else '') + f'{seconds:.1f}s'


class Progress:
    """Update one terminal line; keep redirected logs to a few milestones."""
    last = None

    def update(self, label, done, total):
        if not total:
            return
        tty = sys.stdout.isatty()
        steps = 100
        if not tty:
            steps = 4 if total >= 50 else 1
        key = (label, done * steps // total)
        if key == self.last or (not tty and not key[1]):
            return
        self.last = key
        text = f'  {label}: {done:,}/{total:,} ({done * 100 // total}%)'
        if tty:
            text = '\r' + text
        end = '' if tty and done < total else '\n'
        print(text, end=end, flush=True)

    def learning(self, event):
        stage = event['stage']
        if stage == 'parallel':
            print(f"  {event['name']}: {event['workers']} worker(s) | "
                  f"{event['cpus']} CPUs | {event['available']:,} MiB available", flush=True)
        elif stage == 'nlp':
            self.update('NLP', event['processed'], event['total'])
            if event['processed'] == event['total']:
                print(f"  Cache hits: NER {event['ner_hits']:,} | BIO DA {event['da_hits']:,} | "
                      f"Dependency trees {event['tree_hits']:,}", flush=True)
        elif stage == 'task_source_prepare':
            self.update(f"(4) Dependency Discovery ({event['channel']})", event['processed'], event['total'])
        elif stage == 'cover_generate':
            print('Generating candidate Services', flush=True)
        elif stage == 'cover_generated':
            print(f"(5) Ruleset Optimisation (Model Checking) | {event['count']:,} candidate Services", flush=True)
        elif stage == 'cover_root':
            self.update('Matching Requests (S) against Services (R)', event['processed'], event['total'])
        elif stage == 'cover_select':
            print('  Removing conflicts and contradictions', flush=True)
        elif stage == 'cover_verify':
            self.update('Final model checking', event['processed'], event['total'])


DEFAULT_TASK = 'GetWeather'
TASKS = ('RateBook', 'AddToPlaylist', 'BookRestaurant', 'GetWeather',
         'PlayMusic', 'SearchCreativeWork', 'SearchScreeningEvent')
TASK_NAMES = {name.casefold(): name for name in TASKS}
TASK_NAMES.update({str(number): name for number, name in enumerate(TASKS, 1)})


def parse_task(value):
    task = TASK_NAMES.get(value.strip().casefold())
    if task is None:
        raise argparse.ArgumentTypeError(f"Unknown task {value!r}. Choose from: {', '.join(TASKS)}")
    return task


def _prepare_local_snips_task(task, rows, forms, concepts, config, work, workers):
    """Release parser and NER weights before MC starts."""
    logging.getLogger('stanza').setLevel(logging.WARNING)
    progress = Progress().learning
    print('(3) NLP Module | Named Entity Recognition, BIO, DA, Universal Dependencies', flush=True)
    runtime = prepare_snips_nlp(rows, forms, concepts, config, work, progress=progress)
    payload, syntax, ner = prepare_task(task, rows, dict(parser_config=config, runtime=runtime),
                                      workers=workers, progress=progress)
    write_json(work/'prepared.json.gz', payload)
    return runtime['concepts']['sha256'], syntax.entries, ner.entries


def _preparation_receipt(work):
    """Reuse a preparation only if every referenced file is intact."""
    from knowledge_base.Services_read import load as read_json

    try:
        receipt = read_json(work/'completion.json')
        files = {work/'prepared.json.gz': receipt['prepared_sha256']}
        for name in NLP_FILES:
            files[work/name] = receipt['nlp'][name]
        for field in ('syntax', 'ner'):
            for path, checksum in receipt[field].values():
                files[Path(path)] = checksum
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None
    for path, checksum in files.items():
        if not path.is_file() or file_hash(path) != checksum:
            return None
    return receipt


def isolated_snips_preparation(task, rows, forms, concepts, config, work, workers):
    """Return only paths; never pickle a second whole Task into the parent."""
    from concurrent.futures import ProcessPoolExecutor
    from nlp_module.NLP_entry import IndexedSentenceData, NLPResultCache
    with NLPResultCache(work, 'prepared').locked('prepare'):
        receipt = _preparation_receipt(work)
        if receipt is not None:
            print('NLP Module and Dependency Discovery | Using cached training details', flush=True)
        else:
            with ProcessPoolExecutor(1, mp_context=mp.get_context('spawn')) as pool:
                binding, trees, ner = pool.submit(_prepare_local_snips_task,
                    task, rows, forms, concepts, config, work, workers).result()

            def encode(entries):
                return {str(i): [str(path), checksum] for i, (path, checksum) in entries.items()}

            receipt = dict(binding=binding, syntax=encode(trees), ner=encode(ner),
                           nlp={name:file_hash(work/name) for name in NLP_FILES},
                           prepared_sha256=file_hash(work/'prepared.json.gz'))
            write_json(work/'completion.json', receipt)

    def indexed(field):
        paths = {}
        for index, (path, checksum) in receipt[field].items():
            paths[int(index)] = Path(path), checksum
        return IndexedSentenceData(paths)

    payload = read_prepared(work/'prepared.json.gz')
    return payload, indexed('syntax'), indexed('ner'), receipt['binding']


def learning_directory(root, task, data):
    return root / task / ('learning_supplementing' if data == 'supplementing' else 'learning')


def snips_learning_task(task, count, workers, parent, *, data='denoised'):
    from knowledge_base.Services_read import digest
    started = time.perf_counter()
    logging.getLogger('stanza').setLevel(logging.WARNING)
    inputs = supplemented_inputs if data == 'supplementing' else snips_inputs
    rows, forms, concepts, entry = inputs(task, count)
    policy = 'automatic' if workers is None else str(workers)
    print(f"Learning Stage | {task} | workers: {policy}", flush=True)
    destination = learning_directory(parent.resolve(), task, data)
    print(f'Training data: {data}', flush=True)
    print(f'(1) MWE Detection | (2) Concept Identification | {len(rows):,} training utterances', flush=True)
    config = parser_config()
    work = STANZA_NLP_CACHE/'learning'/task/digest([code_hash(), rows, forms, concepts, config])
    payload,syntax,ner,_ = isolated_snips_preparation(
        task, rows, forms, concepts, config, work, workers)
    start_learning = time.perf_counter()
    result = learn_sf_prepared(payload,syntax,ner_by_index=ner,workers=workers,
        parser_config=config, progress=Progress().learning)
    learning_seconds = time.perf_counter()-start_learning
    summary = result['summary']
    dd_counts = dict(cat_services=summary['cat_rule_count'], below_threshold=summary['below_R'],
                     concept_services=len(result['rules']))
    publish_learning(destination, work, result, roc=concepts['roc'], training_data=data, requested=len(rows), dd=dd_counts,
                     participating=len(payload['training_rows']), concept_fit_sentences=entry['sentences'],
                     learning_seconds=learning_seconds, total_seconds=time.perf_counter()-started)
    final = summary['final']
    loss = final['loss_components']
    retained = len(result['candidate_resources']['rules'])
    print(f"Learning complete in {elapsed(started)} | {retained:,} of {len(result['rules']):,} Services retained")
    print(f"Loss={final['L']} "
          f"(omission {loss['omission']}, conflict {loss['conflict']}, contradiction {loss['contradiction']})")
    if not result['summary']['eligible_Rstar']:
        print('No eligible R*. This run cannot be used for Reasoning.')
    print(f'Output: {destination}', flush=True)
    return destination


def _term(node):
    kind, value = node['kind'], node['value']
    if kind in {'WORD', 'MWE'}:
        return json.dumps(value, ensure_ascii=False)
    if kind == 'CON':
        prefix, separator, name = value.partition(':')
        kind, value = (prefix, name) if separator else (kind, value)
    # NER nodes and NE:... concept references denote the same category.
    if kind == 'NER':
        kind = 'NE'
    category = {'MCAT': 'MaxCat', 'ECAT': 'ExtCat', 'NE': 'NerCat'}.get(kind, 'MixedCat')
    return f'{category}[{value}]'


def _dependencies(raw):
    atom = json.loads(raw)
    via = atom.get('via') or atom.get('parent')
    source = 'x'
    if via:
        source = _term(via)
        yield f'hasDep(x, {source})'
    yield f'hasDep({source}, {_term(atom)})'


def condition_text(base, deps):
    terms = [f"x ∈ {_term(base)}"]
    for dep in deps:
        terms.extend(_dependencies(dep))
    return ' ∧ '.join(terms)


def service_text(service):
    """Public notation only. Matching still uses the full directed antecedents."""
    alternatives = [condition_text(view['base'], view['deps']) for view in service['antecedents']]
    body = alternatives[0] if len(alternatives) == 1 else '(' + ') ∨ ('.join(alternatives) + ')'
    return f"∀x, {body} ⇒ fill_slot(slot[{service['target']}], x)"


def service_entries(services):
    """The ordered Service list shared by the report writer and model check."""
    ordered = []
    for service in services.values():
        confidence = None
        if 'probability' in service:
            confidence = float(Fraction(service['probability']))
        ordered.append((service['target'], service['condition_count'], service_text(service), confidence))
    selected = []
    for _, _, expression, confidence in sorted(ordered):
        entry = dict(service=expression)
        if confidence is not None:
            entry['confidence'] = confidence
        selected.append(entry)
    return selected


def learning_report(directory, summary, services):
    """One Service per line; keep numeric confidence in the JSON report."""
    selected = service_entries(services)
    with (directory/'services.txt').open('w', encoding='utf-8') as stream:
        for entry in selected:
            print('Service: ' + entry['service'], file=stream)
    write_json(directory/'learning_result.json', dict(summary, retained_services=len(selected), services=selected))


def publish_learning(destination, work, result, *, roc, **statistics):
    from shutil import copyfile
    task, summary = result['task'], result['summary']
    parameters = dict(summary['hyperparameters'], native_outside_top_k=NER_TOP_K,
                      ner_score_diff_threshold=NER_SCORE_DIFF_THRESHOLD)
    parameters['min_service_confidence'] = float(Fraction(parameters.pop('min_rule_confidence')))
    final = summary['final']
    report = dict(task=task, **statistics, parameters=parameters,
                  final=dict(L=final['L'], loss_components=final['loss_components']),
                  eligible_Rstar=summary['eligible_Rstar'])
    retired = ('rules.txt', 'learning_result.json.gz', 'model.json.gz', 'model.json',
               'summary.json', 'completion.json', 'Stanza.jsonl')
    with stage_output(destination, retired=retired) as out:
        for name in ('NER.jsonl', 'UD.jsonl'):
            copyfile(work / name, out / name)
        learning_report(out, report, result['candidate_resources']['rules'])
        save_learning_knowledge(out, roc, result['candidate_resources'],
                                result['model'] if summary['eligible_Rstar'] else None)


def run_snips(task=DEFAULT_TASK, count=None, workers=WORKERS, output=None, *, data='denoised'):
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    cmd = [sys.executable,'-B','-u',str(Path(__file__).resolve()),'--local-snips-worker',
           '--task',task,f'--{data}-data','--output',str(output or OUTPUT_ROOT)]
    if workers is not None: cmd += ['--workers',str(workers)]
    if count is not None: cmd += ['--sentences',str(count)]
    subprocess.run(cmd,check=True,env=env)


def check_snips_inputs(task=None, *, data='denoised', count=None):
    """Load training inputs without starting the models or writing output."""
    tasks = (parse_task(task),) if task else [name for name in TASKS if snips_roc_path(name).is_file()]
    if not tasks:
        raise FileNotFoundError('No SNIPS task has a configured ROC.')
    inputs = supplemented_inputs if data == 'supplementing' else snips_inputs
    checked = {}
    for name in tasks:
        rows, _, _, _ = inputs(name, count)
        checked[name] = len(rows)
        print(f'[{name}] Input check passed: {len(rows)} sentences, MWE and Concept inputs available.', flush=True)
    print('Input checks complete. No models loaded, no training.', flush=True)
    return checked


def add_data_flags(parser, *, reasoning=False):
    modes = parser.add_mutually_exclusive_group(required=reasoning)
    if reasoning:
        modes.add_argument('--original-data', action='store_const', dest='data', const='original',
                           help='Evaluate the denoised model on the original validation split.')
    modes.add_argument('--denoised-data', action='store_const', dest='data', const='denoised',
                       help='Use denoised data (Learning default).')
    modes.add_argument('--supplementing-data', action='store_const', dest='data', const='supplementing',
                       help='Train with additional labeled examples or evaluate that model on denoised validation data.')
    if not reasoning:
        parser.set_defaults(data='denoised')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_flags(parser)
    parser.add_argument('--task', type=parse_task,
                        help=f"Task name or number (default: {DEFAULT_TASK}). Tasks: {', '.join(TASKS)}.")
    parser.add_argument('--sentences', type=int, metavar='N', help='Fit non-preset MAX and learn Services on the first N sentences (default: all).')
    parser.add_argument('--workers', type=int, default=WORKERS, help='DD and Model Checking processes (default: automatic).')
    parser.add_argument('--output', type=Path, help='Output root (default: tmp/output). Each completed run replaces the previous results for the same task and mode.')
    parser.add_argument('--check-inputs', action='store_true',
                        help='Check inputs without training (all tasks with a configured ROC by default).')
    parser.add_argument('--local-snips-worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if (args.workers is not None and args.workers < 1) or (args.sentences is not None and args.sentences < 1):
        parser.error('--workers and --sentences must be positive integers')
    task = args.task or DEFAULT_TASK
    if (args.task or not args.check_inputs) and not snips_roc_path(task).is_file():
        parser.error(f'No ROC configured for {task}: {snips_roc_path(task)}')
    if args.check_inputs:
        return check_snips_inputs(args.task, data=args.data, count=args.sentences)
    if args.local_snips_worker:
        if args.task not in TASKS or args.output is None:
            parser.error('The Learning worker requires --task and --output')
        return snips_learning_task(args.task,args.sentences,args.workers,args.output,data=args.data)
    try:
        return run_snips(task, args.sentences, args.workers, args.output, data=args.data)
    except subprocess.CalledProcessError as error:
        # The worker already reported the original exception.
        raise SystemExit(error.returncode) from None


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        import traceback
        traceback.print_exception(type(error), error, error.__traceback__)
        print(f'Learning stopped: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        sys.exit(1)
