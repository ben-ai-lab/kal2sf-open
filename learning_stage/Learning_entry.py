"""Learning: SNIPS inputs, MWE and syntax details, Concept identification, R discovery, MC and RSO."""
from fractions import Fraction
from pathlib import Path
import gzip
import json
import re

from knowledge_base.KB_settings import KB_DIR
from knowledge_base.Services_read import (
    MODEL_PROTOCOL, PIPELINE_PROTOCOL, digest, indexed_nlp_digest,
    load as read_json, validate_model,
)
from knowledge_base.Services_store import FrozenFramePool, PackedAudit
from learning_stage.concept_identification import training_rows
from learning_stage.dependency_discovery import (
    GENERATION_PROTOCOL, PREPARED_PROTOCOL, PROTOCOL, _init_preparation_worker,
    discover_observations, generate_candidates,
)
from learning_stage.learning_settings import MIN_RULE_CONFIDENCE
from nlp_module.NLP_stanza_toolkit import project_sentence_row
from nlp_module.NLP_entry import IndexedSentenceData
from learning_stage.invoke_RSO import POLICY, ruleset_optimisation
from rule_set_optimization.loss_calculation import LOSS_ORDER, LOSS_POLICY, OPTIMIZATION_ORDER


def prepare_task(task, rows, manifest, *, progress=None, workers=1):
    """Prepare rule observations from the Task's cached NLP details."""
    from nlp_module.NLP_entry import INPUT_PROTOCOL, get_task_nlp_data

    rows = [project_sentence_row(row) for row in rows]
    syntax, mwes, ner, bundle = get_task_nlp_data(rows, manifest, progress=progress)
    payload = prepare_sf(rows, task, None, syntax, global_concepts=bundle, mwes_by_index=mwes,
        ner_by_index=ner, training_ne_by_index=manifest['runtime'].get('training_ne'),
        provenance=dict(demo_input_protocol=INPUT_PROTOCOL, sentence_disk_cache=False),
        workers=workers, progress=progress)
    indices = [r['dataset_index'] for r in payload['training_rows']]
    if isinstance(ner, IndexedSentenceData):
        selected = ner.subset(indices)
    else:
        selected = {i: ner[i] for i in indices}
    return payload, syntax, selected


def prepare_sf(data, task, schema, syntax_by_index, *, workers=1, progress=None, **kwargs):
    """Prepare saved whole-sentence details, serially or with bounded workers."""
    from learning_stage.parallelism import automatic_workers
    if workers is None:
        workers = automatic_workers(stage='DD', progress=progress)
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    rows = training_rows(data)
    workers = min(workers, len(rows)) if rows else 1
    bundle = kwargs.get('global_concepts')
    if bundle is None:
        raise ValueError('Prepare global training Concepts before any SF Task')
    if workers == 1:
        return _prepare_sf(rows, task, schema, syntax_by_index, workers=workers, progress=progress, **kwargs)

    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor

    # Limit BLAS threads only while the DD workers inherit the environment.
    names = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
    previous = {name: os.environ.get(name) for name in names}
    try:
        os.environ.update(dict.fromkeys(names, '1'))
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                 initializer=_init_preparation_worker,
                                 initargs=(tuple(bundle['schema']), bundle['registry'])) as executor:
            return _prepare_sf(rows, task, schema, syntax_by_index, _executor=executor,
                               workers=workers, progress=progress, **kwargs)
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _prepare_sf(rows, task, schema, syntax_by_index, *, mwes_by_index=None, provenance=None,
               debug_output=None, recognition_channel=None, ner_by_index=None,
               allow_multi_intent=False, global_concepts=None,
               training_ne_by_index=None, _executor=None, workers=1, progress=None):
    """Build one label-level DD population; only S needs the observed NE types."""
    from learning_stage.concept_identification import hybrid_schema
    from learning_stage.concept_identification import bind_global_concepts
    frozen, registry = bind_global_concepts(global_concepts, rows)
    hybrid = hybrid_schema(frozen)
    if schema is not None and schema != frozen:
        raise ValueError('Task may not override global Concept knowledge')
    if hybrid and recognition_channel not in (None, 'NER_POS'):
        raise ValueError('Hybrid Iset preparation must retain both channels, not select only one')
    if hybrid and ner_by_index is None:
        raise ValueError('Two-round preparation requires saved raw-sentence NER')
    from learning_stage.concept_identification import validate_source_data
    validate_source_data(task, rows, frozen, syntax_by_index, ner_by_index, global_concepts,
                             hybrid=hybrid, allow_multi_intent=allow_multi_intent)
    if debug_output is not None and not callable(debug_output):
        raise ValueError('SF debug output must be a callable sink')
    from nlp_module.named_entity_recognition import (
        schema_roc,
        select_training_ne,
        seal_training_ne,
    )
    from learning_stage.MWE_detection import canonical_training_mwes, SENTENCE_PROTOCOL
    inventory, mwes_by_index = canonical_training_mwes(rows, syntax_by_index, mwes_by_index or {})
    # Only training S consumes constrained NE; R comes from labelled Sets and the ROC.
    training_ne = None
    if schema_roc(frozen) is not None:
        training_ne = training_ne_by_index
        if training_ne is None:
            from nlp_module.named_entity_recognition import SNIPSRankedNER
            with SNIPSRankedNER(memory_entries=0) as decoder:
                training_ne = {}
                for row in rows:
                    index = row['dataset_index']
                    training_ne[index] = select_training_ne(row, ner_by_index[index], frozen, decoder)
    # A Cat is the full training label. A second pass over POS/NER would
    # repeat exactly the same label paths, irrespective of the ROC.
    result = discover_observations(rows, task, frozen, registry, syntax_by_index,
        mwes_by_index=mwes_by_index, debug_output=debug_output,
        provenance=dict(provenance or {}, mwe_inventory=inventory, mwe_sentence_protocol=SENTENCE_PROTOCOL),
        allow_multi_intent=allow_multi_intent, global_concepts=global_concepts,
        _executor=_executor, workers=workers, progress=progress)
    meta = result['provenance']
    meta['matching_protocol'] = PIPELINE_PROTOCOL
    if ner_by_index is not None:
        meta['ner_by_index_sha256'] = indexed_nlp_digest(
            ner_by_index, (row['dataset_index'] for row in result['training_rows']))
    if training_ne is not None:
        meta['training_bio_ne'] = seal_training_ne(result['training_rows'], training_ne, task)
    return result


# Restore the training observations produced by the preparation worker.
_SPACE = re.compile(r'[ \t\r\n]*')


class _PreparedJSONReader:
    OBJECTS = {(), ('provenance',), ('provenance', 'channel_observations')}
    ARRAYS = {('observations',), ('provenance', 'channel_observations', 'NER'),
              ('provenance', 'channel_observations', 'POS')}

    def __init__(self, stream, chunk_size=1024**2):
        self.stream, self.chunk_size = stream, chunk_size
        self.buffer, self.pos, self.eof = '', 0, False
        self.hook = FrozenFramePool()
        self.decoder = json.JSONDecoder(object_hook=self.hook)
        self.pos_observations = None
        self.source_frames = {}

    def fill(self, size=None):
        chunk = self.stream.read(size or self.chunk_size)
        self.buffer = self.buffer[self.pos:] + chunk
        self.pos = 0
        if not chunk:
            self.eof = True

    def space(self):
        while True:
            self.pos = _SPACE.match(self.buffer, self.pos).end()
            if self.pos < len(self.buffer) or self.eof:
                return
            self.fill()

    def peek(self):
        self.space()
        return self.buffer[self.pos:self.pos+1]

    def error(self, message):
        raise json.JSONDecodeError(message, self.buffer, self.pos)

    def atom(self):
        self.space()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
            except json.JSONDecodeError:
                if self.eof:
                    raise
            else:
                # A token at a buffer boundary may be an unfinished number,
                # e.g. 12 followed by 3, .5 or e-2 in the next chunk.
                if end < len(self.buffer) and self.buffer[end] in ' \t\r\n,:]}':
                    self.pos = end
                    return value
                if self.eof:
                    self.pos = end
                    return value
            # Grow geometrically for one large value, not quadratically by
            # repeatedly decoding it after every fixed-size append.
            self.fill(max(self.chunk_size, len(self.buffer) - self.pos))

    def value(self, path):
        char = self.peek()
        if char == '{' and path in self.OBJECTS:
            self.pos += 1
            result = {}
            if self.peek() == '}':
                self.pos += 1
                return self.hook(result)
            while True:
                if self.peek() != '"':
                    self.error('Expecting property name enclosed in double quotes')
                name = self.atom()
                if self.peek() != ':':
                    self.error("Expecting ':' delimiter")
                self.pos += 1
                result[name] = self.value(path + (name,))
                char = self.peek()
                self.pos += 1
                if char == '}':
                    return self.hook(result)
                if char != ',':
                    self.error("Expecting ',' delimiter")
        if char == '[' and path in self.ARRAYS:
            self.pos += 1
            return self.observations(path[-1] != 'NER')
        return self.atom()

    def observations(self, is_pos):
        # The top-level observations and the POS channel serialize the same list.
        # Verify the second copy while streaming, without retaining a duplicate.
        alias = is_pos and self.pos_observations is not None
        rows = self.pos_observations if alias else []
        count = 0
        if self.peek() != ']':
            while True:
                row = self.atom()
                if alias:
                    if count >= len(rows) or row != rows[count]:
                        raise ValueError('Two-round source feature identities differ')
                else:
                    self.pack(row)
                    rows.append(row)
                count += 1
                char = self.peek()
                if char == ']':
                    break
                if char != ',':
                    self.error("Expecting ',' delimiter")
                self.pos += 1
        self.pos += 1
        if alias and count != len(rows):
            raise ValueError('Two-round source feature identities differ')
        if is_pos:
            self.pos_observations = rows
        return rows

    def pack(self, row):
        source, frames = row['observation_id'], row['frames']
        previous = self.source_frames.get(source)
        if previous is not None and previous == frames:
            row['frames'] = previous
        else:
            row['frames'] = self.source_frames[source] = PackedAudit(frames)

    def read(self):
        result = self.value(())
        if self.peek():
            self.error('Extra data')
        return result


def read_prepared(path):
    """Release the reader and its deduplication pool before rule generation."""
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return _PreparedJSONReader(stream).read()


def two_stage_metrics(state):
    return {k: state[k] for k in (*OPTIMIZATION_ORDER, 'm', 'L', 'rule_count',
        'loss_components', 'channel_loss')}


def _check_learning_inputs(payload, syntax, ner):
    """Check the frozen task and external NLP details once, before RSO."""
    from learning_stage.concept_identification import STRUCTURE_PROTOCOL
    from learning_stage.MWE_detection import SENTENCE_PROTOCOL

    meta, schema = payload['provenance'], payload['schema']
    if (payload['protocol'] != PREPARED_PROTOCOL or meta['matching_protocol'] != PIPELINE_PROTOCOL
            or meta['dependency_generation_protocol'] != GENERATION_PROTOCOL
            or meta['sf_structure_protocol'] != STRUCTURE_PROTOCOL
            or meta['mwe_sentence_protocol'] != SENTENCE_PROTOCOL):
        raise ValueError('Training data is outdated; regenerate preparation')
    if meta['knowledge_sha256'] != digest(schema):
        raise ValueError('Frozen Concept knowledge changed after preparation')

    rows = {r['dataset_index']: r['text'] for r in payload['training_rows']}
    observations = payload['observations']
    if not observations or len(rows) != len(payload['training_rows']):
        raise ValueError('Empty observations or duplicate training indices')
    if (meta['recognition_channel'] != 'CAT' or
            len({o['observation_id'] for o in observations}) != len(observations)):
        raise ValueError('Expected unique label-level DD observations')
    for ob in observations:
        text = rows[ob['dataset_index']]
        lo, hi = ob['char_span']
        if ob['sentence'] != text or not 0 <= lo < hi <= len(text) or ob['surface'] != text[lo:hi]:
            raise ValueError('Source span does not match the training sentence')

    for audit in meta['tree_audit']:
        if audit['status'] != 'no_admitted_tree' and digest(syntax[audit['dataset_index']]) != audit['syntax_sha256']:
            raise ValueError('Learning syntax differs from prepared details')
    if ner is None or indexed_nlp_digest(ner, rows) != meta['ner_by_index_sha256']:
        raise ValueError('Learning NER differs from prepared raw-sentence details')


def learn_sf_prepared(payload, syntax_by_index, *, ner_by_index=None, progress=None,
                      incremental=True, min_rule_confidence=None,
                      workers=1, blind_syntax_by_index=None, parser_config=None):
    """Keep rules with correct hits and no undefended errors; verify with a fresh MC."""
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError('workers must be a positive integer')
    if min_rule_confidence is None:
        min_rule_confidence = MIN_RULE_CONFIDENCE
    from rule_set_optimization.remove_hallucination_rules import static_matching_cache

    _check_learning_inputs(payload, syntax_by_index, ner_by_index)
    with static_matching_cache(enabled=incremental, trusted=True):
        return learn_cover(payload, syntax_by_index, ner_by_index=ner_by_index, progress=progress,
            min_rule_confidence=min_rule_confidence, workers=workers, blind_syntax_by_index=blind_syntax_by_index,
            parser_config=parser_config)


def learn_cover(payload, syntax, *, ner_by_index, workers, progress, min_rule_confidence,
                blind_syntax_by_index=None, parser_config=None):
    from nlp_module.NLP_stanza_toolkit import backend_identity, strip_terminal_punctuation
    from nlp_module.named_entity_recognition import schema_roc, prepared_training_ne
    from nlp_module.universal_dependency import tree_weights

    rows = payload['training_rows']
    minimum = Fraction(str(min_rule_confidence))
    if not 0 <= minimum <= 1:
        raise ValueError('Minimum rule confidence must be in [0, 1]')
    sha = digest(payload)
    identity = backend_identity()
    if any(strip_terminal_punctuation(row['text']) != row['text'] for row in rows):
        raise ValueError('Training data still contains terminal punctuation; regenerate it before RSO')
    weights_by_index = {}
    for row in rows:
        i = row['dataset_index']
        src = syntax[i]
        weights_by_index[i] = tree_weights(src['trees'])
        if src['diagnostics'].get('parser_identity') != identity:
            raise ValueError('Source CT is not current Stanza DA; regenerate the training syntax and Concept cache')

    ne_audit = None
    if schema_roc(payload['schema']) is not None:
        ner_by_index, ne_audit = prepared_training_ne(
            rows, payload['provenance'].get('training_bio_ne'), payload['schema'])

    if progress:
        progress(dict(stage='cover_generate'))
    candidates = generate_candidates(payload, minimum, sha, weights_by_index=weights_by_index)
    rules, rejected = candidates['rules'], candidates['below_R']
    if progress:
        progress(dict(stage='cover_generated', count=len(rules)))
    final, ids, state, traces, reference_slot_count = ruleset_optimisation(
        payload, candidates, syntax, ner_by_index, identity=identity,
        annotated=ne_audit is not None, blind_syntax_by_index=blind_syntax_by_index,
        parser_config=parser_config, workers=workers, progress=progress,
    )

    metrics = two_stage_metrics(state)
    eligible = state['L'] == 0
    resources = final if eligible else None
    parameters = dict(min_rule_confidence=str(minimum))
    policy = 'independent-native-all-training-sentences'
    if ne_audit is not None:
        policy = 'all-training-sentences-r-trees-local-bio-da-native-outside-strict-span-v6'

    model = dict(
        protocol=MODEL_PROTOCOL, task=payload['task'], status='available' if eligible else 'no_rstar',
        rso_policy=POLICY, resources=resources, resources_sha256=digest(resources),
        hyperparameters=parameters, learning_input_sha256=sha, discovery_protocol=PIPELINE_PROTOCOL,
        mc_protocol=PIPELINE_PROTOCOL, sf_protocol=PROTOCOL, loss_order=list(LOSS_ORDER),
        optimization_order=list(OPTIMIZATION_ORDER), final_metrics=metrics,
        terminal_metrics=state['terminal_metrics'], mc_loss_policy=LOSS_POLICY,
        reference_slot_count=reference_slot_count, final_full_verification=True, final_verification_policy=policy)
    validate_model(model)

    summary = dict(
        status='complete' if eligible else 'complete_with_omissions', eligible_Rstar=eligible,
        rso_policy=POLICY, hyperparameters=parameters, final=metrics, terminal_metrics=state['terminal_metrics'],
        selected_ids=sorted(ids), cat_rule_count=candidates['cat_rule_count'], below_R=rejected,
        evaluations=1, optimization_groups=traces)
    if ne_audit is not None:
        summary.update(training_mc_ne=ne_audit, training_tree_source='same_prepared_syntax_as_R',
                       span_scoring=state['span_scoring'])
    summary.update(final_full_verification=True, final_verification_policy=policy)
    return dict(protocol=PIPELINE_PROTOCOL, task=payload['task'], model=model, final_state=state,
                rso_policy=POLICY, candidate_resources=final, rules=rules, stages=traces, trace=traces,
                input_sha256=sha, loss_order=list(LOSS_ORDER), optimization_order=list(OPTIMIZATION_ORDER),
                summary=summary)


# SNIPS training inputs

def dataset_directory(data, task):
    """Resolve the directory for one Task and input split."""
    root = Path(__file__).resolve().parents[1] / 'datasets'
    if task == 'GetWeather':
        folders = {'original': 'GetWeather_original', 'denoised': 'Getweather_denoised',
                   'supplementing': 'GetWeather_supplemental_data'}
        return root / 'snips_experiment' / folders[data]
    folders = {'original': 'snips', 'denoised': 'snips_denoised', 'supplementing': 'snips_supplementing'}
    return root / folders[data] / task


def snips_inputs(task, count):
    return _read_snips_inputs(task, count)


def supplemented_inputs(task, count):
    """Append annotated examples in memory, before fitting any vocabulary."""
    filename = 'train_GetWeather_supplemental.json' if task == 'GetWeather' else 'supplement.json'
    path = dataset_directory('supplementing', task) / filename
    supplement = read_json(path)
    if supplement.get('MAX') or (task == 'GetWeather' and set(supplement) != {'rasa_nlu_data'}):
        raise ValueError(f'{path}: supply annotated training examples only, not MAX entries')
    extra = supplement['rasa_nlu_data']['common_examples']
    if not isinstance(extra, list) or (task == 'GetWeather' and not extra):
        raise ValueError(f'Invalid training supplement: {path}')
    return _read_snips_inputs(task, count, extra=extra)


def _read_snips_inputs(task, count, *, extra=()):
    from learning_stage.concept_identification import snips_concepts
    source = dataset_directory('denoised', task) / f'train_{task}_full.json'
    raw = read_json(source)['rasa_nlu_data']['common_examples']
    base_count = len(raw)
    raw.extend(extra)
    if not base_count or any(r['intent'] != task for r in raw):
        raise ValueError(f'Invalid training data for {task}')
    if count is not None and not 1 <= count <= len(raw):
        raise ValueError(f'--sentences must be between 1 and {len(raw)}')
    rows = training_rows(raw[:count])
    for row in rows[base_count:]:
        if any(sv['value'] != row['text'][sv['start']:sv['end']] for sv in row['entities']):
            raise ValueError(f"{task}: misaligned supplement #{row['dataset_index']}")
    concepts = snips_concepts(task, rows)
    from learning_stage.MWE_detection import training_occurrences
    records = read_json(KB_DIR / 'snips_mwe_elements.json')[task]
    mwes = training_occurrences(rows, records)
    return rows, mwes, concepts, dict(sentences=len(rows))
