"""Read and verify knowledge artifacts; never infer a missing model."""

from pathlib import Path
from hashlib import sha256
import gzip
import json


PROJECT = Path(__file__).resolve().parents[1]
MODEL_PROTOCOL = 'kal2-current-model-v3-basic-ud'
PIPELINE_PROTOCOL = 'sf-joint-actual-parent-centre-local-requests-v12'
SF_SERVICE_PROTOCOL = 'sf-complete-rule-antecedents-v8'


def key(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def validate_model(model):
    from learning_stage.dependency_discovery import PROTOCOL as SF_PROTOCOL
    from rule_set_optimization.loss_calculation import LOSS_ORDER, LOSS_POLICY

    if (model['protocol'] != MODEL_PROTOCOL or model['sf_protocol'] != SF_PROTOCOL
            or model['discovery_protocol'] != PIPELINE_PROTOCOL or model['mc_protocol'] != PIPELINE_PROTOCOL
            or model['mc_loss_policy'] != LOSS_POLICY or not model['final_full_verification']):
        raise ValueError('Expected a current, fully verified SF model')

    metrics = model['final_metrics']
    parts = metrics['loss_components']
    terminal = model['terminal_metrics']
    if (set(parts) != set(LOSS_ORDER) or any(type(n) is not int or n < 0 for n in parts.values())
            or metrics['L'] != sum(parts.values()) or metrics['m'] != parts['omission']
            or terminal['fn'] != parts['omission'] or terminal['fp'] != parts['conflict'] + parts['contradiction']
            or terminal['tp'] + terminal['fn'] != model['reference_slot_count']):
        raise ValueError('Final slot counts and loss disagree')

    resources = model['resources']
    eligible = metrics['L'] == 0
    if model['status'] != ('available' if eligible else 'no_rstar') or eligible != (resources is not None):
        raise ValueError('Only zero-loss models may provide R*')
    if digest(resources) != model['resources_sha256']:
        raise ValueError('Selected model resources changed')
    if eligible:
        from reasoning_stage.service_request_matching import validate_resources
        validate_resources(resources)
    return model


def load(path):
    """Read JSON or compressed JSON from disk."""
    path = Path(path)
    with (gzip.open(path, 'rt', encoding='utf-8') if path.suffix == '.gz' else path.open(encoding='utf-8')) as stream:
        return json.load(stream)


def load_learning_model(directory):
    """Restore the sealed schema using only files from one Learning output."""
    from learning_stage.concept_identification import lexical_forms, roc_routes

    model = load(directory / 'model.json')
    routes = roc_routes(load(directory / 'ROC.json'))
    maximum = load(directory / 'MAX.json')
    extensions = load(directory / 'EXT.json')
    types = sorted({tag for _, tags in routes.values() for tag in tags})
    for label, info in model['resources']['schema'].items():
        route, tags = routes[label]
        info['concept_route'] = 'NER' if route == 'NE' else route
        info['sentence_roc_types'] = types
        if tags:
            info['ner_values'] = tags
        if route.endswith('MAX'):
            info.update(lexical_forms(route, maximum[label]))
        elif route.endswith('EXT'):
            info.update(original=maximum[label], expanded=extensions[label], extended=extensions[label])
            info.update(lexical_forms(route, maximum[label] + extensions[label]))
    return model


def indexed_nlp_digest(data, indices):
    """Identical to digest({int_id: row, ...}), decoding one sentence at a time."""
    h = sha256(b'{')
    for n,i in enumerate(sorted(indices)):
        if type(i) is not int:
            raise ValueError('Integer sentence index required')
        if n:
            h.update(b',')
        h.update(key(str(i)).encode())
        h.update(b':')
        h.update(key(data[i]).encode())
    h.update(b'}')
    return h.hexdigest()


def digest(value):
    """Canonical SHA256; encode Task collections in C-backed batches.

    Split the knowledge/data wrappers, then encode up to 256 records at
    once. Small rules use the C encoder directly, without walking them twice.
    """
    result = sha256()
    for chunk in canonical_chunks(value):
        result.update(chunk)
    return result.hexdigest()


def canonical_chunks(value):
    """Canonical JSON bytes without materialising a complete Task/model."""
    active = set()
    wrappers = {'observations', 'channel_observations', 'provenance', 'resources',
                'services', 'rules', 'views', 'dd_distribution', 'groups',
                'recognition', 'schema', 'models'}

    def emit(item):
        if isinstance(item, dict) and (item.keys() & wrappers or any(
                isinstance(v, (dict, list, tuple)) and len(v) > 256 for v in item.values())):
            if id(item) in active:
                raise ValueError('Circular reference detected')
            active.add(id(item))
            yield b'{'
            for index, (name, child) in enumerate(sorted(item.items())):
                if index:
                    yield b','
                encoded_name = key(name) if isinstance(name, str) else key({name: None})[1:-6]
                yield encoded_name.encode()
                yield b':'
                yield from emit(child)
            yield b'}'
            active.remove(id(item))
        elif isinstance(item, dict) and len(item) > 256:
            items = sorted(item.items())
            yield b'{'
            for start in range(0, len(items), 256):
                if start:
                    yield b','
                yield key(dict(items[start:start+256]))[1:-1].encode()
            yield b'}'
        elif isinstance(item, (list, tuple)) and len(item) > 256:
            from itertools import islice
            yield b'['
            rows, first = iter(item), True
            while batch := list(islice(rows, 256)):
                if not first:
                    yield b','
                yield key(batch)[1:-1].encode()
                first = False
            yield b']'
        else:
            yield key(item).encode()

    yield from emit(value)


def validate_sf_services(resources):
    """Reject missing/stale service caches rather than fall back to Set matching."""
    from rule_set_optimization.remove_hallucination_rules import static_value
    static_value('validated_sf_services',
        (resources['rules'], resources['schema'], resources.get('services', {})), (),
        lambda: _validate_sf_services(resources))
    return True


def _validate_sf_services(resources):
    from rule_set_optimization.remove_hallucination_rules import shared_digest, frozen_digest
    from learning_stage.concept_identification import STRUCTURE_PROTOCOL
    pack = resources.get('services', {})
    if (pack.get('protocol') != SF_SERVICE_PROTOCOL or
            pack.get('structure_protocol') != STRUCTURE_PROTOCOL or
            pack.get('rules_sha256') != frozen_digest(resources['rules']) or
            pack.get('schema_sha256') != frozen_digest(resources['schema']) or
            pack.get('sha256') != shared_digest({k:v for k,v in pack.items() if k != 'sha256'})):
        raise ValueError('Missing/stale HSA Concept services; rebuild from original training frames')
    return _validate_service_groups(resources)


def _validate_service_groups(resources):
    from rule_set_optimization.remove_hallucination_rules import static_value
    pack = resources['services']
    if not pack.get('provenance', {}).get('observations_sha256'):
        raise ValueError('Missing source data provenance')
    from learning_stage.dependency_discovery import validate_distribution
    validate_distribution(pack.get('dd_distribution'))
    if pack['dd_distribution'].get('observations_sha256') != pack['provenance']['observations_sha256']:
        raise ValueError('DD and Service training records are missing or inconsistent. Run Learning again.')
    for rule in resources['rules'].values():
        static_value('validated_service_view_group', (rule,), (), lambda: _validate_service_view_group(rule))
    return True


def _validate_service_view_group(rule):
    from reasoning_stage.service_request_matching import service_outputs

    views = rule['antecedents']
    if not isinstance(views, list) or len({key(v) for v in views}) != len(views):
        raise ValueError('Missing/duplicate Concept service views')
    raw = [json.loads(d) for d in rule['source_pattern']['deps']]
    for view in views:
        base = view['base']
        if (set(view) - {'output_concepts'} != {'base', 'deps'} or set(base) != {'kind', 'value'} or
                base['kind'] not in ('CON','POS','NER') or not isinstance(base['value'], str) or not base['value']
                or base['value'] in ('?', 'UNKNOWN')):
            raise ValueError('Service centre must be a Concept or observed type')
        if 'output_concepts' in view and (not isinstance(view['output_concepts'], list) or
                not view['output_concepts'] or any(not isinstance(c,str) or not c or '.' in c
                for c in view['output_concepts'])):
            raise ValueError('Invalid service output Concept provenance')
        service_outputs(rule, view)
        if view['deps'] != sorted(set(view['deps'])):
            raise ValueError('Noncanonical Concept service dependencies')
        projected = [json.loads(d) for d in view['deps']]
        # Conversion may collapse equal semantic atoms, not add/drop syntax.
        def shape(d):
            return {k:v for k,v in d.items() if k not in ('kind','value')}
        for atom in projected:
            if atom.get('kind') not in ('CON','POS','NER','WORD','MWE') or not atom.get('value'):
                raise ValueError('Unconverted Set / invalid Concept service endpoint')
            if not any(shape(d) == shape(atom) and
                       (d['kind'] == 'SET' and atom['kind'] in ('CON','POS','NER') or d == atom) for d in raw):
                raise ValueError('Service conversion changed dependency structure')
        for atom in raw:
            if not any(shape(d) == shape(atom) and
                       (atom['kind'] == 'SET' and d['kind'] in ('CON','POS','NER') or d == atom) for d in projected):
                raise ValueError('Service conversion lost a dependency')
    return True


def file_hash(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            value.update(block)
    return value.hexdigest()


def code_hash():
    files = {str(p.relative_to(PROJECT)): file_hash(p)
        for package in ('learning_stage', 'rule_set_optimization', 'knowledge_base',
                        'reasoning_stage', 'nlp_module', 'demo_experiments')
        for p in sorted((PROJECT / package).rglob('*')) if p.suffix in ('.py', '.java') and '__pycache__' not in p.parts}
    return digest(files)
