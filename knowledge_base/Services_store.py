"""Store compact in-memory records and write completed knowledge artifacts."""

from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from knowledge_base.Services_read import SF_SERVICE_PROTOCOL, _validate_service_groups, digest
from pathlib import Path
from sys import getsizeof, intern
from tempfile import TemporaryDirectory
import gzip
import json
import operator
import pickle
import zlib


KNOWLEDGE_PROTOCOL = 'sf-recognition-case-sensitive-max-ext-v12'


@contextmanager
def stage_output(destination, *, retired=()):
    """Publish a completed Task stage, keeping the previous result on failure."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix='.' + destination.name + '-') as temp:
        new = Path(temp) / 'new'
        new.mkdir()
        yield new
        old = Path(temp) / 'old'
        if destination.exists():
            # Preserve notes and Finder metadata; obsolete numbered sentence files are outputs.
            if destination.is_symlink():
                raise ValueError(f'Output directory must not be a symbolic link: {destination}')
            for path in destination.rglob('*'):
                relative = path.relative_to(destination)
                target = new / relative
                if path.is_symlink():
                    raise ValueError(f'Symbolic link in output directory: {path}')
                if relative.as_posix() in retired:
                    continue
                if (relative.parent in (Path('sentence_nlp_data'), Path('debug/sentence_nlp_data'))
                        and path.name.split('.')[0].isdigit()
                        and path.name.partition('.')[2] in ('json', 'json.gz')):
                    continue
                if path.is_dir() != target.is_dir():
                    raise ValueError(f'Conflicting file or directory in output: {path}')
                if target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.hardlink_to(path)
            destination.rename(old)
        try:
            new.rename(destination)
        except BaseException:
            if old.exists():
                old.rename(destination)
            raise


def save(path, value, *, indent=2):
    """Save JSON or compressed JSON, then publish the completed file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.pending')
    with (gzip.open(pending, 'wt', encoding='utf-8') if path.suffix == '.gz' else pending.open('w', encoding='utf-8')) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=None if path.suffix == '.gz' else indent)
    pending.replace(path)
    return path


def save_learning_knowledge(directory, roc, resources, model):
    """Publish the vocabularies even when no zero-loss model was found."""
    maximum, extensions, profiles = {}, {}, {}
    for label, source in resources['schema'].items():
        info = profiles[label] = dict(source)
        route = info.pop('concept_route')
        info.pop('ner_values', None)
        info.pop('sentence_roc_types')
        if route.endswith('MAX'):
            maximum[label] = info.pop('hybrid_max_forms' if route == 'NE+MAX' else 'lexicon_forms')
        elif route.endswith('EXT'):
            maximum[label] = info.pop('original')
            extensions[label] = info.pop('expanded')
            info.pop('extended')
            info.pop('hybrid_ext_forms' if route == 'NE+EXT' else 'lexicon_forms')
    save(directory / 'ROC.json', roc)
    save(directory / 'MAX.json', maximum)
    save(directory / 'EXT.json', extensions)
    if model is not None:
        save(directory / 'model.json', dict(model, resources=dict(resources, schema=profiles)), indent=None)


def compile_sf_knowledge(schema, observations, training_rows, *, mwe_inventory=None):
    """Frozen shared Concepts plus this Task's sources, never test labels."""
    from learning_stage.concept_identification import (
        FIELDS, OCCURRENCE_FEATURE_POLICY, exact_max_matching, member_surface_key, typed_channel,
    )
    from learning_stage.dependency_discovery import iter_observation_frames
    from nlp_module.NLP_stanza_toolkit import normal, POS_EXTRACTION_PROTOCOL

    correspondence = {
        name: dict(concept=info.get('concept_name', name.rsplit('.', 1)[-1]), roles=['regular'])
        for name, info in schema.items()
    }
    terms = defaultdict(set)
    for ob in observations:
        name = ob['target']
        terms[name].add(member_surface_key(schema[name])(ob['surface']))

    for name, entry in schema.items():
        member_key = member_surface_key(entry)
        if 'lexicon_forms' in entry:
            # Use the same run-specific vocabulary as candidate identification.
            terms[name] = set(map(member_key, entry['lexicon_forms']))
            continue
        if exact_max_matching(entry):
            if 'omission_max_forms' in entry:
                # The supplemental matcher has its own lexicon; do not widen
                # an existing MAX provider or admit every original member.
                terms[name] = set(entry['omission_max_forms'])
                continue
            terms[name].update(entry.get('original', ()))
            continue  # MAX stores observed surfaces, not normalized or expanded variants.
        if entry.get('global_concept_protocol') or entry.get('concept_route') in ('NE+MAX', 'EXT'):
            terms[name].update(map(member_key, entry.get('original', [])))
        if entry.get('concept_route') == 'NE+MAX':
            continue  # MAX is original membership, never an EXT expansion.
        extended = entry.get('extended', [])
        mapping = entry.get('normalization_map', {})
        terms[name].update(map(member_key, extended))
        terms[name].update(map(member_key, mapping))

    # Index observed types by Concept; each rule still uses its own source frame.
    occurrence_types = defaultdict(set)
    for ob in observations:
        info = schema[ob['target']]
        if info.get('recognition_policy') != OCCURRENCE_FEATURE_POLICY:
            continue
        channel = typed_channel(info)
        for frame in iter_observation_frames(ob):
            feature = frame.get('observed_feature', frame['base'].get('feature'))
            if (not isinstance(feature, dict) or set(feature) != {'kind', 'value'}
                    or feature['kind'] != channel or not isinstance(feature['value'], str)):
                raise ValueError('Missing occurrence-local recognition feature; rebuild prepared frames from saved syntax/NER')
            if feature['value'] not in ('', '?', 'UNKNOWN', 'O'):
                occurrence_types[correspondence[ob['target']]['concept']].add(feature['value'])

    entries = {}
    for name, info in sorted(schema.items()):
        concept = correspondence[name]['concept']
        record = dict(kind=info['kind'])
        if info.get('semantic_hybrid'):
            field = 'hybrid_ext_forms' if info.get('concept_route') == 'NE+EXT' else 'hybrid_max_forms'
            record.update(semantic_hybrid=True, **{field: info[field]})
        if info.get('concept_route') == 'NE+MAX' and info.get('max_fallback'):
            record.update(max_fallback=True, recognition_channel=info['recognition_channel'])
        for field in (*FIELDS, 'concept_pipeline_protocol', 'set_class'):
            if field in info:
                record[field] = deepcopy(info[field])
        if 'recognition_policy' in info:
            record['recognition_policy'] = info['recognition_policy']
            if info['recognition_policy'] == OCCURRENCE_FEATURE_POLICY:
                record['source_type_values'] = sorted(occurrence_types[concept])
        if info.get('strict_selected_types'):
            record['strict_selected_types'] = True
        channel = typed_channel(info)
        if channel is not None:
            field = channel.lower()
            record.update(recognition_channel=channel,
                **{field+'_values': sorted(info.get(field+'_values', [])),
                   field+'_by_element': deepcopy(info.get(field+'_by_element', {}))})
        entry = entries.setdefault(concept, dict(record, forms=set(), roles=['regular']))
        if {k: v for k, v in entry.items() if k not in ('forms', 'roles')} != record:
            raise ValueError('Inconsistent recognition knowledge for Concept: ' + concept)
        # Cached NE types are not a word list. Hybrids keep their own inventory.
        if 'sentence_roc_types' not in info or 'ner_values' not in info:
            entry['forms'].update(terms[name])
    for entry in entries.values():
        entry['forms'] = sorted(entry['forms'])

    mwes = set()
    for ob in observations:
        mwes.update(ob.get('mwe_surfaces', []))
        for frame in ob['frames']:
            for atom in frame['deps']:
                atom = json.loads(atom)
                if atom['kind'] == 'MWE':
                    mwes.add(atom['value'])
    mwe_meta = {}
    if mwe_inventory is not None:
        from learning_stage.MWE_detection import SENTENCE_PROTOCOL
        if (mwe_inventory != sorted(set(mwe_inventory)) or
                any(not isinstance(x,str) or normal(x)!=x or not x for x in mwe_inventory)
                or not mwes <= set(mwe_inventory)):
            raise ValueError('Training MWE selection differs from frozen Task vocabulary')
        mwes=set(mwe_inventory)
        mwe_meta['mwe_sentence_protocol']=SENTENCE_PROTOCOL
    return dict(protocol=KNOWLEDGE_PROTOCOL, pos_extraction_protocol=POS_EXTRACTION_PROTOCOL,
                concepts=entries, complex_concepts={}, set_concepts=correspondence,
                mwes=sorted(mwes),**mwe_meta,
                provenance=dict(training_rows_sha256=digest(training_rows),
                    observations_sha256=digest(observations), schema_sha256=digest(schema)))


def seal_sf_services(rules, schema, *, provenance, dd_distribution):
    """Bind completed R to its schema and training details without rescoring."""
    from learning_stage.concept_identification import STRUCTURE_PROTOCOL
    from rule_set_optimization.remove_hallucination_rules import frozen_digest, shared_digest, static_value

    services = dict(protocol=SF_SERVICE_PROTOCOL, structure_protocol=STRUCTURE_PROTOCOL,
                    rules_sha256=frozen_digest(rules), schema_sha256=frozen_digest(schema),
                    provenance=provenance, dd_distribution=dd_distribution)
    services['sha256'] = shared_digest(services)
    # Newly computed hashes need no second pass. Loaded packs are verified on read.
    resources = dict(rules=rules, schema=schema, services=services)
    static_value('validated_sf_services', (rules, schema, services), (), lambda: _validate_service_groups(resources))
    return services


# Compact records shared by Dependency Discovery and Model Checking.
class FrozenFramePool:
    """Share equal fields while constructing frozen observations, never entire mutable records."""
    def __init__(self, max_key_bytes=8 * 1024**2):
        self.values = OrderedDict()
        self.index_lists = {}
        self.key_bytes = 0
        self.max_key_bytes = max_key_bytes

    def indices(self, value):
        if len(value) <= 4 and all(type(x) is int for x in value):
            token = tuple(value)
            saved = self.index_lists.get(token)
            if saved is not None:
                return saved
            if len(self.index_lists) < 16384:
                self.index_lists[token] = value
        return value

    def __call__(self, record):
        # Immutable names/serialized dependencies recur across sentences and
        # channels. Share strings; keep each mutable record/list independent.
        record = {intern(k): intern(v) if isinstance(v, str) else v
                  for k, v in record.items()}
        for field, value in record.items():
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, str):
                        value[i] = intern(item)
                    elif isinstance(item, list):
                        value[i] = self.indices(item)
                record[field] = self.indices(value)
        if not {'base', 'deps', 'paths', 'trees', 'atom_lexicon'} <= record.keys():
            return record
        for field, value in record.items():
            if not isinstance(value, (dict, list)):
                continue
            encoded = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
            token = (type(value), encoded)
            entry = self.values.get(token)
            if entry is not None:
                record[field] = entry[0]
                self.values.move_to_end(token)
                continue
            size = getsizeof(encoded) + 256
            if size > self.max_key_bytes:
                continue
            while self.values and self.key_bytes + size > self.max_key_bytes:
                _, (_, old_size) = self.values.popitem(last=False)
                self.key_bytes -= old_size
            self.values[token] = (value, size)
            self.key_bytes += size
        return record


def _readonly(*args, **kwargs):
    raise TypeError('Completed audit is read-only; deepcopy before editing')


class PackedAudit(list):
    """An immutable details list, restored only while being read.

    Pickle's memo stores shared objects once, addressing repeats by index.
    There is no disk file and no retained decoded cache or live matcher.
    """
    __slots__ = ('_data', '_count')
    append = extend = insert = pop = remove = clear = sort = reverse = _readonly
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _readonly

    def __init__(self, rows):
        self._count = len(rows)
        self._data = zlib.compress(pickle.dumps(rows, protocol=pickle.HIGHEST_PROTOCOL), 1)

    def _read(self):
        return list(self)

    @classmethod
    def concatenate(cls, parts):
        result = cls.__new__(cls)
        blocks, count = [], 0
        for part in parts:
            packet = part if isinstance(part, cls) else cls(part)
            blocks.extend((packet._data,) if isinstance(packet._data, bytes) else packet._data)
            count += len(packet)
        result._data, result._count = tuple(blocks), count
        return result

    def __len__(self):
        return self._count

    def __bool__(self):
        return bool(self._count)

    def __iter__(self):
        blocks = (self._data,) if isinstance(self._data, bytes) else self._data
        for block in blocks:
            yield from pickle.loads(zlib.decompress(block))

    def __getitem__(self, index):
        return self._read()[index if isinstance(index, slice) else operator.index(index)]

    def __eq__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        if len(self) != len(other):
            return False
        return self._read() == (other._read() if isinstance(other, PackedAudit) else other)

    def __ne__(self, other):
        result = self.__eq__(other)
        return NotImplemented if result is NotImplemented else not result

    def __contains__(self, value):
        return value in self._read()

    def count(self, value):
        return self._read().count(value)

    def index(self, value, start=0, stop=None):
        return self._read().index(value, start, self._count if stop is None else stop)

    def __add__(self, other):
        return self._read() + other

    def __radd__(self, other):
        return other + self._read()

    def __deepcopy__(self, memo):
        result = deepcopy(self._read(), memo)
        memo[id(self)] = result
        return result

    def copy(self):
        return self._read()

    def __reduce_ex__(self, protocol):
        return _restore, (self._data, self._count)

    def __retained_children__(self):
        return self._data, self._count

    def __repr__(self):
        size = len(self._data) if isinstance(self._data, bytes) else sum(map(len, self._data))
        return f'<PackedAudit length={self._count} bytes={size}>'


def _restore(data, count):
    result = PackedAudit.__new__(PackedAudit)
    result._data, result._count = data, count
    return result
