"""(2) Concept Identification — training annotations, lexicons and shared Concept routes."""

from __future__ import annotations
from knowledge_base.KB_settings import KB_DIR
from copy import deepcopy
from collections import Counter, defaultdict
from fractions import Fraction
from collections.abc import Mapping
from functools import cached_property
from nlp_module.NLP_stanza_toolkit import (
    TOKEN_SPACE,
    constituency_tokens,
    indices_overlapping_char_span,
    normal,
    span_pos_data,
    token_records,
)
import re
from knowledge_base.Services_read import digest, load as read_json
from rule_set_optimization.remove_hallucination_rules import frozen_digest, share_static_inputs, static_value
from nlp_module.NLP_stanza_toolkit import span_pos, leaf_records
from functools import lru_cache
from nlp_module.NLP_stanza_toolkit import allows_span, ner_text, project_sentence_row


STRUCTURE_PROTOCOL = 'hsa-global-two-pass-full-atomic-sn-v11-gap2-no-and-or-global-roles'
ROOT_CONCLUSION = 'root_set_full_sn'
PROTOCOL = 'ne20-member-pf1of10-ne-and-constituent-coverage-global-maxima-v5'
NE_SELECTION = 'member-recognized-votes-pf1of10-ne-coverage-global-max-head-types-v4'
NO_CONSTITUENT = 'disabled-for-noncomplex-ne-only-v1'
NE_TOP_K = None
NE_FLOOR = '1/10'
FIELDS = ('concept_route_protocol', 'concept_route', 'recognition_channels')
SNIPS_NE_ROUTES = ('NER', 'NE+MAX', 'NE+EXT')
EXT_ROUTES = ('EXT', 'NE+EXT')
CHANNELS = {**{r: ['NER'] for r in SNIPS_NE_ROUTES},
            'MAX': [], 'EXT': []}
HYBRID_CENTRE_PROTOCOL = 'parallel-ne-and-all-observed-max-v7'
NE_CHAIN_PROTOCOL = 'ne-member-coverage-fully-extended-overlapping-chain-head-types-v2'
HSA_REGISTRY_PROTOCOL = "hsa-training-two-pass-full-atomic-sn-v7-gap2-no-and-or-global-roles"
GLOBAL_CONCEPT_PROTOCOL = "sf-global-training-concepts-v18-member-pf-minimum-constituent-cover"
POS_VOTE_PROTOCOL = "cross-set-element-ct-frequency-v3-strict-lca"
POS_SELECTION_PROTOCOL = "top2-minimum-element-pos-cover-v2"
ISET_SELECTION_PROTOCOL = "top2-ne-complex-cover-pos-residual-minimum-cover-v2"
NER_FREQUENCY_THRESHOLD = 0.1
POS_TOP_K = 2
NER_SPAN_PROTOCOL = 'experiment-native-ne-alternatives-before-rule-matching-v1'
OCCURRENCE_FEATURE_POLICY = 'source-occurrence-observable-features-v1'
SELECTED_TYPE_POLICY = 'selected-cover-observable-features-v2'


# 训练标注与 Concept 准备入口

def analyze_training(data, syntax_by_index, *, registry=None):
    """Analyze ALL training with saved trees and return Concept-grouped HSA data."""
    from nlp_module.NLP_stanza_toolkit import (
        syntax_token_records as token_records,
        validate_sentence_syntax,
    )
    from knowledge_base.Services_read import digest
    rows = training_rows(data)
    if not rows or set(syntax_by_index) != {r['dataset_index'] for r in rows}:
        raise ValueError('Global HSA requires saved syntax for every training row, and no other rows')
    registry = build_registry_from_syntax(rows, syntax_by_index) if registry is None else registry
    records = []
    for row in rows:
        idx, text = row['dataset_index'], row['text']
        syntax = syntax_by_index[idx]
        trees = validate_sentence_syntax(text, syntax)['trees']
        tokens = ({'token_records': token_records(text, syntax['trees'][0])}
                  if syntax['trees'] else None)
        units = analyze_hierarchical_structure(text, row['entities'], token_analysis=tokens, registry=registry)
        add_tree_votes(text, units, trees)
        records.append(dict(dataset_index=idx, sentence=text, ner_text=ner_text(row), intent=row['intent'], hsa_sets=units,
                            admitted_tree_ids=[t['tree_id'] for t in trees]))
    result = aggregate_training_sets(records, registry)
    result.update(training_rows={str(r['dataset_index']): digest(r) for r in rows},
                  syntax_sha256={str(i): digest(syntax_by_index[i]) for i in sorted(syntax_by_index)})
    return result


CONFIGURED_CLASSES = {'Mcat': 'MAX_REACHED', 'Ecat': 'FULLY_OBTAINABLE', 'NE': 'INFINITE', 'NE+MAX': 'INFINITE'}


def valid_vocabulary(original, expanded):
    """Frozen members are exact surfaces: sorted, unique and disjoint across both lists."""
    for members in (original, expanded):
        if not isinstance(members, list):
            return False
        if any(not isinstance(v, str) or not v or v != v.strip() for v in members):
            return False
        if members != sorted(set(members)):
            return False
    return set(original).isdisjoint(expanded)


def configured_decision(name, existing, setting):
    """Build a Concept from its approved ROC setting and training members."""
    if not isinstance(setting, str) or setting not in CONFIGURED_CLASSES:
        raise ValueError(f'{name}: unknown Concept setting: {setting}')
    category = CONFIGURED_CLASSES[setting]
    lexical, extendable = category != 'INFINITE', setting == 'Ecat'
    return dict(concept_setting=setting, set_class=category,
                expansion_complete=extendable,
                class_reason=f'Explicit configured Concept route: {setting}.', source='configuration',
                classification_available=True, finite=lexical, exhaustible=lexical,
                extendable=extendable, representation='LEXICAL' if lexical else 'NE',
                original=list(existing), expanded=[], normalization_map={v: v for v in existing})


def compatible_classification(decision):
    if not isinstance(decision, Mapping):
        return False
    setting = decision.get('concept_setting')
    if not isinstance(setting, str) or setting not in CONFIGURED_CLASSES:
        return False
    category = CONFIGURED_CLASSES[setting]
    original, expanded = decision.get('original'), decision.get('expanded')
    lexical, extendable = category != 'INFINITE', setting == 'Ecat'
    return (decision.get('set_class') == category
            and decision.get('finite') is lexical and decision.get('exhaustible') is lexical
            and decision.get('extendable') is extendable
            and decision.get('representation') == ('LEXICAL' if lexical else 'NE')
            and (bool(original) or 'sentence_roc_types' in decision)
            and valid_vocabulary(original, expanded)
            and decision.get('normalization_map') == {v: v for v in original}
            and (decision.get('expansion_complete') is True if extendable else not expanded)
            and isinstance(decision.get('class_reason'), str) and bool(decision['class_reason'].strip()))


def snips_roc_path(task):
    return KB_DIR.parent / task / 'snips_ROC.json'


def read_snips_roc(task):
    path = snips_roc_path(task)
    if not path.is_file():
        raise FileNotFoundError(f'No ROC configured for {task}: {path}')
    return read_json(path)


def roc_routes(roc):
    """Interpret a label's lexical source and NE types identically in both stages."""
    routes = {}
    for label, sources in roc.items():
        if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
            raise ValueError(f'Expected a list of ROC sources for {label}')
        tags = [s[3:] for s in sources if s.startswith('NE:')]
        lexical = [s for s in sources if s in ('MAX', 'EXT')]
        parts = (['NE'] if tags else []) + lexical
        routes[label] = '+'.join(parts), tags
    return routes


def snips_concepts(task, rows):
    """Use fixed MAX lists where configured; fit other labels on the selected rows."""
    from nlp_module.NLP_stanza_toolkit import POS_EXTRACTION_PROTOCOL
    from nlp_module.BIO_tagging_DA import TRAINING_DA_PROTOCOL
    from learning_stage.learning_settings import NER_TOP_K

    roc = read_snips_roc(task)
    routes = roc_routes(roc)
    preset_file = KB_DIR / 'snips_max_elements.json'
    presets = read_json(preset_file).get(task, {}) if preset_file.is_file() else {}
    ext_vocab = {}
    if any(route.endswith('EXT') for route, _ in routes.values()):
        ext_vocab = read_json(KB_DIR / 'snips_ext_elements.json')[task]
    for label in presets:
        if label not in routes or routes[label][0] not in ('MAX', 'NE+MAX'):
            raise ValueError(f'{task}: no MAX route for {label}')

    members = {label: set(presets.get(label, ())) for label in roc}
    for row in rows:
        for sv in row['entities']:
            label = sv['entity']
            if label not in roc:
                raise ValueError(f'{task}: unknown training label {label}')
            if label not in presets:
                members[label].add(row['text'][sv['start']:sv['end']])

    all_tags = set()
    for _, tags in routes.values():
        all_tags.update(tags)
    types = sorted(all_tags)
    settings = {'MAX': 'Mcat', 'EXT': 'Ecat', 'NE': 'NE', 'NE+MAX': 'NE+MAX', 'NE+EXT': 'Ecat'}
    schema, decisions = {}, {}
    for label in sorted(roc):
        route, tags = routes[label]
        forms = members[label]
        original = sorted(forms)
        decision = configured_decision(label, original, settings[route])
        decision.update(set_types=['set'], standalone_original=original,
                        reasoning_expansion_enabled=decision['extendable'])
        if route.endswith('EXT'):
            decision['expanded'] = sorted(set(ext_vocab[label]['expanded']) - forms)
            forms = forms.union(decision['expanded'])
        if tags:
            decision.update(route_fields('NER' if route == 'NE' else route), semantic_task=task,
                            ner_candidate_limit=NER_TOP_K,
                            ner_values=tags, ner_span_alignment='exact', pos_selection_protocol=NO_CONSTITUENT,
                            pos_top_k=0, pos_values=[], pos_by_element={})
            if route == 'NE+MAX':
                decision.update(semantic_hybrid=True, hybrid_centre_protocol=HYBRID_CENTRE_PROTOCOL)
            if route == 'NE+EXT':
                decision['semantic_hybrid'] = True
        if route != 'NE':
            decision.update(lexical_forms(route, forms))
        decisions[label] = decision
        info = dict(decision, semantic_task=task, sentence_roc_types=types,
                    kind='ISET' if tags else 'CON', value=label, hsa_types=['set'],
                    recognition_channel='NER_POS' if tags else 'POS', observable_centers=True,
                    pos_extraction_protocol=POS_EXTRACTION_PROTOCOL, global_concept_protocol=GLOBAL_CONCEPT_PROTOCOL,
                    extended=list(decision['expanded']))
        if tags:
            info['ner_span_protocol'] = NER_SPAN_PROTOCOL
        else:
            info.update(route_fields(route))
        schema[label] = info
    registry = dict(protocol=HSA_REGISTRY_PROTOCOL, regular_sets=sorted(roc), atomic_sets=[], complex_sets=[])
    return dict(schema=annotate_schema(schema), roc=roc, registry=registry, concept_decisions=decisions,
                ner_span_protocol=NER_SPAN_PROTOCOL, protocol=GLOBAL_CONCEPT_PROTOCOL,
                scope='all_training_only', fit_task=task, fit_scope='snips-task-local',
                training_da_protocol=TRAINING_DA_PROTOCOL)


def lexical_forms(route, members):
    """Use the same effective vocabulary in Learning and Reasoning."""
    field = {'NE+MAX': 'hybrid_max_forms', 'NE+EXT': 'hybrid_ext_forms'}.get(route, 'lexicon_forms')
    if route.endswith('EXT'):
        members = {_preserve_case(word) for word in members}
    return {field: sorted(members)}


def bind_global_concepts(bundle, rows):
    """Check scope, then return a private copy; Task code may not rewrite it."""
    if (not isinstance(bundle, dict) or bundle.get('protocol') != GLOBAL_CONCEPT_PROTOCOL or bundle.get('scope') != 'all_training_only'
            or bundle.get('sha256') != digest({k: v for k, v in bundle.items() if k != 'sha256'})):
        raise ValueError('Invalid global training Concept artifact')
    if (bundle.get('registry', {}).get('protocol') != HSA_REGISTRY_PROTOCOL or
            any(info.get('structure_protocol') != STRUCTURE_PROTOCOL for info in bundle['schema'].values())):
        raise ValueError('Stale Atomic Set identities; rebuild global HSA before Task preparation')
    if 'demo_concept_policy' in bundle:
        raise ValueError('Legacy all-MCAT demo policy was removed; rebuild formal Concepts')
    for info in bundle['schema'].values():
        if 'sentence_roc_types' in info:
            continue
        route = validate_route(info, required=True)
        if route in ('NER', 'NE+MAX'):
            expected = select_ne_only(info['ner_counts_by_element'], info['ner_totals_by_element'],
                unknown=info['ner_unknown_by_element'])
            if route == 'NE+MAX':
                expected.update(route_fields('NE+MAX'))
            if any(info.get(k) != v for k, v in expected.items()):
                raise ValueError('Stale NE/Constituent votes or selection; rebuild Concepts')
    if bundle.get('concept_pipeline_protocol'):
        raise ValueError('Legacy experimental Concept caches require fresh role-specific induction')
    if any(not compatible_classification(info) or info.get('extended') != info.get('expanded')
           for info in bundle['schema'].values()):
        raise ValueError('Stale Set classification or expansion; rebuild global Concepts')
    if any(info.get('iset_selection_protocol') != ISET_SELECTION_PROTOCOL or
           info.get('frequency_threshold') != NER_FREQUENCY_THRESHOLD or
           info.get('pos_selection_protocol') != POS_SELECTION_PROTOCOL or info.get('pos_top_k') != POS_TOP_K or
           info.get('recognition_channel') != 'NER_POS'
           for info in bundle['schema'].values()
           if info.get('recognition_channel') == 'NER_POS' and not info.get('concept_route_protocol')):
        raise ValueError('Stale Iset selection; recompute NE/POS covers from saved training details')
    if any(bundle['training_rows'].get(str(r['dataset_index'])) != digest(r) for r in rows):
        raise ValueError('Task row differs from the global training HSA input')
    return deepcopy(bundle['schema']), deepcopy(bundle['registry'])


# 标注位置与训练元素

def analyze_hierarchical_structure(sentence, entities, *, token_analysis=None, registry=None):
    positions = SentenceTokens(sentence, token_analysis)
    spans = positions.spans(entities)
    known = None if registry is None else set(registry['regular_sets'])
    if registry is not None and (registry.get('protocol') != HSA_REGISTRY_PROTOCOL
                                or registry.get('atomic_sets') or registry.get('complex_sets')):
        raise ValueError('Expected an ordinary-Set training registry')
    units = []
    for span in spans:
        name = span['label']
        admitted = known is None or name in known
        kind = 'set' if admitted else 'pending'
        resolution = 'sentence'
        if known is not None:
            resolution = 'training_registry' if admitted else 'pending'
        units.append(dict(few_shot_name=name, type=kind, text=span['value'],
            indices=span['indices'], entities=[name], start_char=span['start_char'],
            end_char=span['end_char'], token_space=span['token_space'],
            hsa_resolution=resolution,
            **identity(name, 'regular' if admitted else 'pending')))
    return units


def build_registry(rows, *, token_analysis_for_row=None):
    names = set()
    for row in rows:
        tokens = token_analysis_for_row(row) if token_analysis_for_row is not None else None
        spans = SentenceTokens(row['text'], tokens).spans(row['entities'])
        if len(spans) != len(row['entities']):
            raise ValueError('Cannot locate every training annotation')
        names.update(span['label'] for span in spans)
    return dict(protocol=HSA_REGISTRY_PROTOCOL, atomic_sets=[],
                regular_sets=sorted(names), complex_sets=[])


def build_registry_from_syntax(rows, syntax_by_index):
    """Read one saved sentence's tokens at a time; do not retain its tree pool."""
    from nlp_module.NLP_stanza_toolkit import syntax_token_records

    def tokens(row):
        syntax = syntax_by_index[row['dataset_index']]
        return ({'token_records': syntax_token_records(row['text'], syntax['trees'][0])}
                if syntax['trees'] else None)

    return build_registry(rows, token_analysis_for_row=tokens)


def aggregate_training_sets(records, registry):
    records = deepcopy(records)
    values, counts = defaultdict(set), defaultdict(lambda: defaultdict(Counter))
    pending, seen = [], set()
    for record in records:
        for unit in record['hsa_sets']:
            name = unit['few_shot_name']
            if unit['type'] == 'pending':
                pending.append(dict(dataset_index=record['dataset_index'], label=name,
                    text=unit['text'], start=unit['start_char'], end=unit['end_char']))
                continue
            concept = name.rsplit('.', 1)[-1]
            value = normal(unit['text'])
            values[name].add(value)
            occurrence = record['dataset_index'], unit['start_char'], unit['end_char'], concept
            votes = counts[concept][value]
            if occurrence not in seen:
                seen.add(occurrence)
                votes.update(unit.get('pos_votes_by_tree', {}).values())
    result = aggregate_results(records)
    result.update(records=records, registry=deepcopy(registry), pending=pending,
        set_types={name: ['set'] for name in values},
        set_values={name: sorted(items) for name, items in values.items()},
        pos_counts={'member': {name: {element: dict(votes) for element, votes in elements.items()}
                              for name, elements in counts.items()}, 'complex': {}})
    return result


def aggregate_results(records):
    groups = {}
    for record in records:
        for unit in record['hsa_sets']:
            name = unit['few_shot_name'].strip()
            concept = member_concept_name(name)
            if not concept or unit['type'] != 'set':
                continue
            group = groups.setdefault(concept, dict(items=set(), set_names=set(),
                set_types=set(), standalone_items=set(), intents=set()))
            group['set_names'].add(name)
            group['set_types'].add('set')
            group['items'].add(unit['text'])
            group['intents'].update(i.strip() for i in str(record.get('intent', '')).split('#') if i.strip())
            if unit['text'].strip():
                group['standalone_items'].add(unit['text'].strip())
    return dict(concept_groups={name: {key: sorted(values) for key, values in group.items()}
                               for name, group in sorted(groups.items())})


_PTB_ALIGNMENT = {
    "-lrb-": "(", "-rrb-": ")",
    "-lsb-": "[", "-rsb-": "]",
    "-lcb-": "{", "-rcb-": "}",
    "``": '"', "''": '"',
}


def _alignment_text(value: str) -> str:
    normalized = str(value).strip().casefold().replace("’", "'")
    return _PTB_ALIGNMENT.get(normalized, normalized)


def _word_to_leaves(sentence: str, leaves: tuple[str, ...]):
    """Legacy whitespace indices: a word may occupy several parser leaves."""
    result = {}
    cursor = 0
    for index, word in enumerate(sentence.split()):
        target = _alignment_text(word)
        start = cursor
        joined = ""
        while cursor < len(leaves):
            joined += _alignment_text(leaves[cursor])
            if not target.startswith(joined):
                return None
            cursor += 1
            if joined == target:
                break
        if joined != target:
            return None
        result[index] = range(start, cursor)
    return result if cursor == len(leaves) else None


def align_hsa_sets_to_tree(sentence: str, sets: list[dict], tree_node: dict) -> list[dict] | None:
    """Use parser indices directly; remap older whitespace indices once."""
    leaves = constituency_tokens(tree_node)
    canonical = bool(sets) and all(item.get("token_space") == "corenlp" for item in sets)
    if canonical:
        if any(not 0 <= int(i) < len(leaves) for item in sets for i in item.get("indices", [])):
            return None
    else:
        mapping = _word_to_leaves(sentence, leaves)
        if mapping is None:
            return None

    rows = deepcopy(sets)
    for row in rows:
        indices = row.get("indices", [])
        if canonical:
            row.setdefault("_source_word_count", len(indices))
        else:
            row["_source_word_count"] = len(indices)
            row["indices"] = [leaf for i in indices for leaf in mapping.get(i, ())]
    return rows


def add_tree_votes(text, units, trees):
    for unit in units:
        unit.update(pos_votes_by_tree={}, pos_vote_protocol=POS_VOTE_PROTOCOL)
    for tree in trees:
        aligned = align_hsa_sets_to_tree(text, units, tree['node'])
        leaves = leaf_records(tree['node'])
        for unit, actual in zip(units, aligned):
            tag = span_pos_data(leaves, actual['indices'])['pos']
            if tag and tag != '?':
                unit['pos_votes_by_tree'][str(tree['tree_id'])] = tag


def member_concept_name(name):
    concept = name.rsplit(".", 1)[-1]
    return None if concept.isupper() and len(concept) <= 8 and concept.isalpha() else concept


class SentenceTokens:
    def __init__(self, sentence, analysis):
        self.text = sentence
        self.analysis = analysis

    @cached_property
    def records(self):
        return token_records(self.analysis)

    @cached_property
    def whitespace(self):
        return [m.span() for m in re.finditer(r"\S+", self.text)]


    def indices(self, start, end):
        if start < 0 or end <= start:
            return []
        if self.analysis is not None:
            return indices_overlapping_char_span(self.records, start, end)
        return [i for i, (a, b) in enumerate(self.whitespace) if a < end and start < b]

    def find(self, value):
        if self.analysis is not None:
            start = self.text.casefold().find(value.casefold())
            if start >= 0:
                return self.indices(start, start + len(value))
        words, target = self.text.split(), value.split()
        width = len(target)
        if not width:
            return []
        # Prefer an exact match anywhere before retrying case-insensitively.
        for fold in (False, True):
            if fold:
                words, target = [w.lower() for w in words], [w.lower() for w in target]
            for i in range(len(words) - width + 1):
                if words[i:i + width] == target:
                    return list(range(i, i + width))
        return []

    def spans(self, entities):
        rows = (dict(value=v, entity=k) for v, k in entities.items()) if isinstance(entities, Mapping) else entities
        spans = []
        for order, entity in enumerate(rows):
            value = str(entity.get("value", "")).strip()
            label = str(entity.get("entity", "")).strip()
            if not value or not label:
                continue
            try:
                start, end = int(entity["start"]), int(entity["end"])
            except (KeyError, TypeError, ValueError):
                start = end = -1
                indices = self.find(value)
            else:
                indices = self.indices(start, end)
            if indices:
                parent, child = label.split(".", 1) if "." in label else (None, label)
                spans.append(dict(value=value, label=label, indices=indices, parent=parent, child=child,
                                  order=order, start_char=start, end_char=end,
                                  token_space=TOKEN_SPACE if self.analysis is not None else "whitespace"))
        return sorted(spans, key=lambda row: (row["indices"][0], row["indices"][-1], row["order"]))


# Concept 配置、词表和 NE 类型

def select_ne_only(counts_by_element, totals_by_element, *, unknown,
                   candidate_limit=None):
    """Member PF, then NE coverage sets and maximum-coverage chain heads.

    PF denominator: sum of this member's recognized type votes across all its
    occurrences/candidates, excluding unknown slots. An empty set stays
    empty. This is Concept induction only, not an S/request confidence filter.
    Retained-member support only orders the displayed types. Raw votes and
    candidate-slot proportions stay available for diagnostics; no new NE calls.
    """
    from nlp_module.named_entity_recognition import LIMIT
    if candidate_limit is None:
        candidate_limit = LIMIT
    if type(candidate_limit) is not int or candidate_limit <= 0:
        raise ValueError('Invalid NE candidate limit')
    if set(counts_by_element) != set(totals_by_element) or set(unknown) != set(counts_by_element):
        raise ValueError('NE details member sets differ')
    rates, retained, recognized, candidate_rates, support = {}, {}, {}, {}, Counter()
    floor = Fraction(NE_FLOOR)
    for e, counts in sorted(counts_by_element.items()):
        total, empty = totals_by_element[e], unknown[e]
        if (type(total) is not int or total <= 0 or total % candidate_limit
                or type(empty) is not int or not 0 <= empty <= total
                or any(not isinstance(t, str) or t in ('', '?', 'O', 'UNKNOWN')
                       or type(n) is not int or not 0 < n <= total for t, n in counts.items())
                or sum(counts.values()) + empty != total):
            raise ValueError('Inconsistent ranked BIO votes/denominator for ' + e)
        recognized[e] = sum(counts.values())
        rates[e] = {t: Fraction(n, recognized[e]) for t, n in sorted(counts.items())} if recognized[e] else {}
        candidate_rates[e] = {t: Fraction(n, total) for t, n in sorted(counts.items())}
        retained[e] = [t for t, p in rates[e].items() if p >= floor]
        support.update(retained[e])
    member_count = len(counts_by_element)
    nonempty = [frozenset(row) for row in retained.values() if row]
    selected, decomposition = coverage_chain_heads(retained)
    selected.sort(key=lambda t: (-support[t], t))
    scores = {t: Fraction(n, member_count) for t, n in sorted(support.items())}
    by_element = {e: [t for t in selected if t in row] for e, row in retained.items()}
    missing = [e for e, tags in by_element.items() if not tags]
    status = 'covered' if rates else 'no_elements_unknown'
    if missing:
        status = 'partial_coverage'
    return dict(route_fields('NER'),
        recognition_channel='NER_POS', iset_selection_protocol=NE_SELECTION,
        ner_candidate_limit=candidate_limit, ner_top_k=NE_TOP_K, frequency_threshold=NE_FLOOR,
        ner_chain_decomposition=dict(decomposition, scope='ne_type_coverage_of_pf_filtered_members',
            nonempty_member_count=len(nonempty), unique_constraint_count=decomposition['unique_set_count'],
            empty_elements=[e for e, row in retained.items() if not row],
            no_ne_elements=[e for e, row in rates.items() if not row],
            pf_empty_elements=[e for e, row in retained.items() if not row and rates[e]],
            all_members_feasible=not missing, all_nonempty_members_covered=not any(
                retained[e] for e in missing)),
        ner_span_alignment='exact',
        ner_selected_ranked_values=selected, ner_values=sorted(selected),
        ner_by_element=by_element, ner_counts_by_element={e: dict(v) for e,v in counts_by_element.items()},
        ner_totals_by_element=dict(totals_by_element), ner_unknown_by_element=dict(unknown),
        ner_occurrences_by_element={e: n // candidate_limit for e,n in totals_by_element.items()},
        ner_probabilities_by_element={e: {t: float(p) for t,p in row.items()} for e,row in rates.items()},
        ner_probability_fractions_by_element={e: {t: str(p) for t,p in row.items()} for e,row in rates.items()},
        ner_probability_denominator='sum_recognized_type_votes_per_member_excluding_unknown',
        ner_recognized_totals_by_element=recognized, ner_filtered_by_element=retained,
        ner_candidate_probabilities_by_element={e: {t:float(p) for t,p in row.items()} for e,row in candidate_rates.items()},
        ner_support_members_by_type=dict(sorted(support.items())), ner_total_members=member_count,
        ner_probability_fractions_by_concept={t: str(p) for t,p in scores.items()},
        ner_cover_elements=[e for e, tags in by_element.items() if tags],
        pos_selection_protocol=NO_CONSTITUENT, pos_top_k=0, pos_values=[], pos_by_element={},
        pos_cover_elements=[], pos_fallback_elements=[], uncovered_elements=missing,
        generalization_status=status,
        coverage_by_element={e: dict(channel='NER', types=tags) for e,tags in by_element.items()})


def coverage_chain_heads(member_types, *, protocol=NE_CHAIN_PROTOCOL):
    """Select all inclusion-maximal PF-filtered type coverage nodes.

    Chains may share nodes and extend fully upwards. Their heads are exactly
    the zero-indegree nodes of the strict-superset DAG. Equal coverage sets
    share one node while retaining ALL type aliases. This is neither a
    disjoint minimum-chain partition nor a minimum set cover.

    For m distinct coverage sets, build O(m**2) subset comparisons and at most
    O(m**2) transient edges. No chain enumeration, matching or path storage is
    needed during fitting; reports can reconstruct chains from the nodes.
    Graph size is bounded by types, not training sentences or occurrences.
    """
    coverage = defaultdict(set)
    for member, types in sorted(member_types.items()):
        if not isinstance(member, str) or not member:
            raise ValueError('Coverage members must be nonempty strings')
        if isinstance(types, (str, bytes)):
            raise ValueError('Member types must be a collection')
        for tag in types:
            if not isinstance(tag, str) or not tag:
                raise ValueError('Coverage types must be nonempty strings')
            coverage[tag].add(member)
    aliases = defaultdict(list)
    for tag, members in sorted(coverage.items()):
        aliases[frozenset(members)].append(tag)
    nodes = sorted(aliases, key=lambda row: (len(row), tuple(sorted(row))))
    node_types = [aliases[node] for node in nodes]
    covered, edge_count = set(), 0
    for smaller, members in enumerate(nodes):
        for larger in range(smaller + 1, len(nodes)):
            if members < nodes[larger]:
                covered.add(smaller)
                edge_count += 1
    heads = [i for i in range(len(nodes)) if i not in covered]
    selected = sorted({tag for head in heads for tag in node_types[head]})
    proof = dict(protocol=protocol, order='proper_superset', head='inclusion_maximum',
        objective='all_inclusion_maximal_coverage_nodes',
        chain_policy='fully_extended_allow_shared_nodes',
        input_set_count=len(coverage), unique_set_count=len(nodes),
        nodes=[sorted(row) for row in nodes], head_ids=heads,
        heads=[sorted(nodes[i]) for i in heads], head_count=len(heads),
        edge_count=edge_count,
        node_types=node_types, head_types=[node_types[i] for i in heads],
        coverage_by_type={t: sorted(members) for t, members in sorted(coverage.items())},
        equal_coverage_policy='retain_all_type_aliases',
        selected_type_count=len(selected), selection='types_at_all_inclusion_maximal_coverage_nodes')
    return selected, proof


def route_fields(route):
    return dict(concept_route_protocol=PROTOCOL, concept_route=route,
                recognition_channels=list(CHANNELS[route]))


def validate_concept_data(info, route, required):
    if route == 'NER' and any(k in info for k in
            ('semantic_hybrid', 'hybrid_max_forms', 'max_fallback', 'hybrid_centre_protocol', 'omission_max_forms')):
        raise ValueError('Pure NE cannot carry MAX fallback; refit Concepts')
    check_typed = required and 'sentence_roc_types' not in info and route in ('NER', 'NE+MAX')
    if check_typed and (
            info.get('iset_selection_protocol') != NE_SELECTION or
            info.get('pos_selection_protocol') != NO_CONSTITUENT):
        raise ValueError('Stale NE selection or constituent fallback; rebuild Concepts and dependent artifacts')
    if check_typed and (
            'ner_top_k' not in info or info['ner_top_k'] is not NE_TOP_K or
            info.get('frequency_threshold') != NE_FLOOR):
        raise ValueError('Stale NE member PF cutoff; rebuild Concepts and dependent artifacts')
    if check_typed:
        fields = {'ner_chain_decomposition': NE_CHAIN_PROTOCOL}
        if (any(info.get(k, {}).get('protocol') != protocol for k, protocol in fields.items())
                or 'ner_hitting_set' in info or 'constituent_hitting_set' in info):
            raise ValueError('Stale chain decomposition details; rebuild Concepts')


def validate_route(info, *, required=False):
    """Fail closed on a changed policy/cache; old unmarked fixtures stay old."""
    if 'demo_concept_policy' in info:
        raise ValueError('Legacy all-MCAT demo policy was removed; rebuild formal Concepts')
    if 'concept_route_protocol' not in info:
        if required:
            raise ValueError('Missing role-specific Concept routing; rebuild Concepts')
        return None
    if info['concept_route_protocol'] != PROTOCOL:
        raise ValueError('Stale Concept route protocol; rebuild Concepts')
    route = info.get('concept_route')
    if route not in CHANNELS or info.get('recognition_channels') != CHANNELS[route]:
        raise ValueError('Invalid Concept recognition route')
    validate_concept_data(info, route, required)
    forbidden = ('pos',) if route in SNIPS_NE_ROUTES else ('ner', 'pos')
    if any(info.get(field + '_values') or any(info.get(field + '_by_element', {}).values())
           for field in forbidden):
        raise ValueError('Forbidden recognition type leaked into Concept route')
    if route in SNIPS_NE_ROUTES and (info.get('pos_top_k', 0) != 0 or
            any(info.get(k) for k in ('constituent_support_by_element', 'residual_counts_by_element',
                'constituent_selected_ranked_values', 'pos_cover_elements', 'pos_fallback_elements',
                'constituent_matches_by_element', 'constituent_filtered_by_element',
                'constituent_probability_fractions_by_element', 'constituent_chain_decomposition'))):
        raise ValueError('Non-Complex Concepts cannot carry constituent fallback details')
    lexical = route in ('MAX', 'EXT')
    if (info.get('kind') == 'CON') != lexical:
        raise ValueError('Concept route differs from lexical/typed representation')
    category = info.get('set_class')
    # Explicitly imported three-way history retains its stored classification.
    category = {'FINITE_EXTENDABLE': 'FULLY_OBTAINABLE',
                'FINITE_NON_EXTENDABLE': 'MAX_REACHED'}.get(category, category)
    if route in ('NER', 'NE+MAX') and category != 'INFINITE':
        raise ValueError('NE-only route requires a typed non-Complex classification')
    if route in EXT_ROUTES and category != 'FULLY_OBTAINABLE':
        raise ValueError('EXT membership requires FULLY_OBTAINABLE')
    if route == 'MAX' and category not in ('MAX_REACHED', 'EXTENSION_INFEASIBLE'):
        raise ValueError('MAX route requires finite member-list classification')
    channel = info.get('recognition_channel')
    if not lexical and channel not in ('NER_POS', 'NER', 'POS'):
        raise ValueError('Missing typed scheduler channel')
    return route


def channel_enabled(info):
    route = validate_route(info)
    return (route is None or route in ('MAX', 'EXT') or
            route == 'NE+MAX' and info.get('max_fallback') or
            info.get('recognition_channel') in CHANNELS[route])


# R、S、Request 共用的 Concept 名称与识别

def lexical_id(info, concept):
    """Only a routed vocabulary is a MAX/EXT provider; Set names are unchanged."""
    route = info.get('concept_route')
    if route in ('MAX', 'NE+MAX'):
        return 'MCAT:' + concept
    if route in ('EXT', 'NE+EXT'):
        return 'ECAT:' + concept
    return concept


def concept_id(feature):
    """NER stores the type in its own field; lexical features already carry their route."""
    return ('NE:' if feature['kind'] == 'NER' else '') + feature['value']


def lexical_feature(info, concept):
    return dict(kind='CON', value=lexical_id(info, concept))


def mc_expected(ob):
    """Atomic and ordinary references are the unchanged complete original SN."""
    labels = ob.get('expected', [ob['target']])
    if isinstance(labels, str):
        labels = [labels]
    return set(labels)


def identity(full_sn, kind='regular'):
    if not isinstance(full_sn, str) or not full_sn or any(not p for p in full_sn.split('.')):
        raise ValueError('A nonempty original SN is required')
    if kind not in ('regular', 'pending'):
        raise ValueError('Only ordinary Set identities are supported')
    _, dot, leaf = full_sn.rpartition('.')
    split_root = kind == 'regular' and bool(dot)
    return dict(structure_protocol=STRUCTURE_PROTOCOL, full_sn=full_sn,
                set_name=full_sn,
                concept_name=leaf if dot else full_sn,
                structure_kind=('pending' if kind == 'pending' else
                                'distinct_root' if split_root else 'root_only'))


def root_observation(ob):
    return ob.get('structure_kind') == 'distinct_root'


def annotate_schema(schema):
    """Keep recognition statistics per full-SN profile, never pool by role."""
    result = deepcopy(schema)
    for name, info in result.items():
        fields = identity(name)
        for field, value in fields.items():
            if field in info and info[field] != value:
                raise ValueError('Stale SF identity: ' + name + '/' + field)
        info.update(fields)
    return result


def rule_outputs(rule, concepts=()):
    # Ordinary Set conclusions already name the complete SN. Matching a shared
    # Concept never replaces their suffix or appends that suffix a second time.
    # Atomic conclusions likewise never borrow the runtime parent's Set name.
    return {rule['target']}


def exact_max_matching(info):
    route = info.get('concept_route')
    return route == 'MAX' or (route == 'NE+MAX' and bool(info.get('max_fallback')))


def _preserve_case(value):
    return ' '.join(value.split())


def member_surface_key(info):
    """MAX compares the literal span; EXT folds whitespace but never case."""
    from nlp_module.NLP_stanza_toolkit import normal
    if exact_max_matching(info):
        return str
    return _preserve_case if info.get('concept_route') in EXT_ROUTES else normal


def constituent_spans(tree):
    """Return exact constituent spans (including single-token preterminals)."""
    spans = set()
    cursor = 0
    def visit(node):
        nonlocal cursor
        begin = cursor
        for child in node['children']:
            if isinstance(child, dict):
                visit(child)
            else:
                cursor += 1
        if cursor > begin:
            spans.add(tuple(range(begin, cursor)))
    visit(tree['node'])
    return sorted(spans)


def tree_roc_types(tree, ner, *, seed_ne_bios=None):
    """Accepted token ranges -> all eligible NE types, for this particular parse."""
    from nlp_module.named_entity_recognition import (
        SNIPS_REASONING_VIEW,
        SNIPS_VIEWS,
        TRAINING_MC_VIEW,
        require_training_mc,
    )
    if ner is not None and ner.get('protocol') == TRAINING_MC_VIEW:
        require_training_mc()
        from nlp_module.named_entity_recognition import local_types
        return local_types(tree, ner, {'winners':ner['span_types']}, seed_ne_bios)
    if ner is None or ner.get('protocol') not in SNIPS_VIEWS:
        return None  # A different decoder, not an empty SNIPS result.
    if ner['protocol'] == SNIPS_REASONING_VIEW:
        from nlp_module.named_entity_recognition import local_types
        if ner.get('defer_boundary_filter'):
            # MC first constructs the complete raw S. Syntax invalidates actual
            # bindings later; it must not change the DD counting population.
            return local_types(tree, ner, {'winners': ner['span_types']})
        return local_types(tree, ner, ner['blind_role_vote'], seed_ne_bios)
    eligible = ner['span_types']
    if not eligible:
        return {}
    spans, matches = tree['spans'], []
    for ids in constituent_spans(tree):
        lo, hi = spans[ids[0]][0], spans[ids[-1]][1]
        bio=f'{lo}:{hi}'
        if seed_ne_bios is not None and bio not in seed_ne_bios:continue
        types = eligible.get(bio)
        if types:
            matches.append((lo, -hi, ids, types))
    # Constituents in ONE tree can nest, but cannot cross. An outer match
    # sorts first; only its shorter descendants lose. Identical BIO keeps all types.
    result, end = {}, -1
    for lo, neg_hi, ids, types in sorted(matches):
        if lo >= end:
            result[ids] = tuple(types)
            end = -neg_hi
    return result


def validate_ner_annotation(text, annotation):
    """Require blind full-sentence model output; missing data is not an O tag."""
    from nlp_module.named_entity_recognition import TRAINING_MC_VIEW, require_training_mc
    if isinstance(annotation, dict) and annotation.get('protocol') == TRAINING_MC_VIEW:
        require_training_mc()
        if (annotation.get('text') != text or annotation.get('gold_labels_used') is not True
                or annotation.get('private_da_used') is not True or 'blind_role_vote' in annotation):
            raise ValueError('Invalid training MC NE input')
        return
    return static_value('validated_ner', (annotation,), text,
                        lambda: _validate_ner_annotation(text, annotation))


def _validate_ner_annotation(text, annotation):
    from nlp_module.named_entity_recognition import RAW_PROTOCOLS, SNIPS_VIEWS
    from nlp_module.named_entity_recognition import ReasoningSentenceNER
    if isinstance(annotation, dict) and annotation.get('protocol') in (ReasoningSentenceNER.protocol, *SNIPS_VIEWS):
        ReasoningSentenceNER.validate_annotation(text, annotation)
        return
    from nlp_module.named_entity_recognition import (
        PROTOCOL as DEFAULT,
        validate_annotation as validate_default,
    )
    if isinstance(annotation, dict) and annotation.get('protocol') in (DEFAULT,*RAW_PROTOCOLS):
        validate_default(text, annotation)
        return
    if isinstance(annotation, dict) and str(annotation.get('protocol', '')).startswith('stanza-ontonotes-ww-multi-'):
        raise ValueError('Non-default Stanza candidates cannot enter formal R/S; rebuild NE with top-15')
    if isinstance(annotation, dict) and ('protocol' in annotation or 'provider' in annotation):
        raise ValueError('Unsupported NER protocol; rebuild details with the current NER configuration')
    if (not isinstance(annotation, dict) or annotation.get('text') != text or
            annotation.get('gold_labels_used') is not False):
        raise ValueError('NER requires the same raw text and blind provenance')
    for field in ('tokens', 'entities'):
        if not isinstance(annotation.get(field), list):
            raise ValueError('Missing raw NER tokens/entities')
        previous = 0
        for item in annotation[field]:
            lo, hi = item.get('start'), item.get('end')
            if (type(lo) is not int or type(hi) is not int or
                    not 0 <= previous <= lo < hi <= len(text) or text[lo:hi] != item.get('text')):
                raise ValueError('Invalid raw NER character alignment')
            if field == 'tokens' and text[previous:lo].strip():
                raise ValueError('Missing raw NER tokens for part of the sentence')
            previous = hi
            if field == 'tokens':
                tag = item.get('ner')
                if (not isinstance(tag, str) or
                        tag != 'O' and (len(tag) < 3 or tag[:2] not in ('B-', 'I-', 'E-', 'S-'))):
                    raise ValueError('Expected raw BIOES token tags')
            elif not isinstance(item.get('type'), str) or item['type'] in ('', 'O', 'UNKNOWN', '?'):
                raise ValueError('Invalid raw NER entity type')
        if field == 'tokens' and text[previous:].strip():
            raise ValueError('Missing raw NER tokens for the end of the sentence')
    if text.strip() and not annotation['tokens']:
        raise ValueError('Missing raw NER token output')


def ner_types_at_span(text,lo,hi,annotation, *, concept=None):
    """Read sentence-level types; blind SNIPS callers must use the tree-aware span_ners.

    Ordinary/Atomic matching stays exact. Unversioned BIOES fixtures can use
    the generic offset view, but archived providers cannot enter it.
    """
    from nlp_module.named_entity_recognition import (
        RAW_PROTOCOLS,
        SNIPS_VIEWS,
        TRAINING_MC_VIEW,
        require_training_mc,
    )
    from nlp_module.named_entity_recognition import PROTOCOL as DEFAULT, types_at_span as default_types
    from nlp_module.named_entity_recognition import ReasoningSentenceNER
    if annotation.get('protocol') == TRAINING_MC_VIEW:
        require_training_mc()
        from nlp_module.named_entity_recognition import accepted_training_spans
        return tuple(accepted_training_spans(annotation).get(f'{lo}:{hi}', ()))
    if annotation.get('protocol') in (DEFAULT,*RAW_PROTOCOLS,*SNIPS_VIEWS,ReasoningSentenceNER.protocol):
        return default_types(annotation, lo, hi, for_r=concept is not None)
    if 'protocol' in annotation or 'provider' in annotation:
        raise ValueError('Unsupported NER protocol; rebuild details with the current NER configuration')
    tokens = [t for t in annotation['tokens'] if t['start'] < hi and t['end'] > lo]
    if not tokens or tokens[0]['start'] != lo or tokens[-1]['end'] != hi:
        return ()
    if len(tokens) == 1:
        if 'ner_types' in tokens[0]:return tuple(tokens[0]['ner_types'])
        tag = tokens[0]['ner']
        return () if tag=='O' else (tag[2:],)
    return tuple(sorted({e['type'] for e in annotation['entities'] if e['start']==lo and e['end']==hi}))


def span_ners(text,tree,ids,annotation, *, _validated=False, tree_ne=None):
    from nlp_module.named_entity_recognition import SNIPS_VIEWS, TRAINING_MC_VIEW
    if not _validated:
        validate_ner_annotation(text,annotation)
    if annotation.get('protocol') == TRAINING_MC_VIEW or annotation.get('protocol') in SNIPS_VIEWS:
        if tree_ne is None:
            tree_ne = tree_roc_types(tree, annotation)
        return tree_ne.get(tuple(ids), ())
    lo,hi=tree['spans'][min(ids)][0],tree['spans'][max(ids)][1]
    return ner_types_at_span(text,lo,hi,annotation)


def typed_channel(info):
    """Return the active typed channel, or None for a lexical route."""
    route = validate_route(info)
    if info.get('concept_route') == 'NE+MAX' and info.get('max_fallback'):
        return None
    category = info.get('set_class')
    if route != 'NE+EXT':
        if category in ('FULLY_OBTAINABLE', 'EXTENSION_INFEASIBLE', 'MAX_REACHED',
                        'FINITE_EXTENDABLE', 'FINITE_NON_EXTENDABLE'):
            return None
        if category not in (None, 'INFINITE'):
            raise ValueError('Unknown Set classification')
    if category is None and info['kind'] == 'CON':
        return None
    channel = info.get('recognition_channel', 'POS')
    if channel == 'NER_POS':
        raise ValueError('NER/POS Concept needs the two-round RSO/reasoning scheduler; '
                         'do not use it as a single-channel or mixed rule pool')
    if channel not in ('POS', 'NER'):
        raise ValueError('Unknown SF recognition channel')
    return channel


def syntax_tags(info, text, tree, ids):
    # Formal typed models use only actual normalized phrase spans. Unrouted
    # legacy schemas keep their explicit single-channel POS representation.
    from nlp_module.constituency_tree import phrase_pool
    if info.get('concept_route_protocol'):
        return phrase_pool(text, tree).get(tuple(ids), ())
    return (span_pos(tree, ids),)


def _matching_channel(info):
    """Read fixed routing once per read-only operation, not once per span.

    Keep typed_channel itself uncached: preparation also uses it while building
    mutable profiles. This helper is for frozen recognition consumers only.
    """
    def read():
        return typed_channel(info), channel_enabled(info)
    return static_value('matching_channel_enabled', (info,), (), read)


def _recognition_channels(knowledge):
    """Small route table for fixed recognition, never a span/result cache."""
    def build():
        return {name: _matching_channel(info) for name, info in knowledge['concepts'].items()}
    return static_value('recognition_channels', (knowledge,), (), build)


def _hybrid_lexicon(info):
    if info.get('concept_route') == 'NE+EXT':
        return info['hybrid_ext_forms'], member_surface_key(info)
    return info['hybrid_max_forms'], str


def _hybrid_member(info, text, tree, ids):
    forms, surface_key = _hybrid_lexicon(info)
    surface = text[tree['spans'][min(ids)][0]:tree['spans'][max(ids)][1]]
    return surface_key(surface) in static_value('semantic_hybrid_forms', (forms,), (), lambda: frozenset(forms))


def accepts_span(info, text, tree, ids, *, known, forms=(), ner=None,
                 _channel=None, _validated_ner=False, tree_ne=None):
    """Check one tree's complete-span feature, keeping POS and NER separate."""
    channel, enabled = _matching_channel(info) if _channel is None else _channel
    if not enabled:
        return False
    if channel is None:
        return known
    field = channel.lower()
    allowed = set(info.get(field + '_values', []))
    if not info.get('strict_selected_types', False):
        for form in forms:
            if form in info.get('forms', []):
                allowed.update(info.get(field + '_by_element', {}).get(form, []))
    if channel == 'POS':
        tags = syntax_tags(info, text, tree, ids)
    else:
        tags = span_ners(
            text, tree, ids, ner or {}, _validated=_validated_ner, tree_ne=tree_ne)
    if info.get('recognition_policy') == OCCURRENCE_FEATURE_POLICY:
        source_types = info.get('source_type_values')
        for tag in tags:
            if tag in (None, '', '?', 'UNKNOWN', 'O'):
                continue
            if source_types is None or tag in source_types:
                return True
        return False
    if info.get('semantic_hybrid') and channel == 'NER' and _hybrid_member(info, text, tree, ids):
        return True
    if channel == 'NER' and not known:
        allowed.discard('O')
    return any(tag not in (None, '?') and tag in allowed for tag in tags)


def centre_features(schema,name,text,tree,ids,ner=None, *, learning=False,
                    _channel=None, _validated_ner=False, tree_ne=None):
    info = schema[name]
    ranked_ne = info.get('semantic_hybrid') or 'sentence_roc_types' in info or (
        info.get('concept_route') == 'NER' and info.get('strict_selected_types'))
    channel, enabled = _matching_channel(info) if _channel is None else _channel
    if channel is None:
        if learning and 'lexicon_forms' in info:
            forms = info['lexicon_forms']
            surface = text[tree['spans'][min(ids)][0]:tree['spans'][max(ids)][1]]
            if member_surface_key(info)(surface) not in static_value(
                    'lexicon_forms', (forms,), (), lambda: frozenset(forms)):
                return []
        return [lexical_feature(info, info.get('concept_name', info.get('value', name.rsplit('.', 1)[-1])))]
    if not enabled:
        # Keep the observation/gold for loss accounting, but generate no service.
        return [dict(kind=channel, value='UNKNOWN')]
    if learning and channel == 'NER' and ranked_ne:
        # This helper describes a particular occurrence. DD projects whole Cats separately.
        features = [dict(kind='NER', value=tag) for tag in info['ner_values']]
        if info.get('semantic_hybrid') and _hybrid_member(info, text, tree, ids):
            features.append(lexical_feature(info, info.get('concept_name', name.rsplit('.', 1)[-1])))
        return features
    if channel == 'NER' and learning:
        if not _validated_ner:
            validate_ner_annotation(text, ner)
        lo, hi = tree['spans'][min(ids)][0], tree['spans'][max(ids)][1]
        tags = ner_types_at_span(text, lo, hi, ner,
            concept=info.get('concept_name', name.rsplit('.', 1)[-1]))
    else:
        tags = syntax_tags(info, text, tree, ids) if channel=='POS' else span_ners(
            text,tree,ids,ner or {}, _validated=_validated_ner, tree_ne=tree_ne)
    # Preserve actual source types for audit; generation/projection separately
    # enforce the selected cover, never relabel a rejected NN as selected DT.
    # Missing model alignment is unknown, not a wildcard.
    if channel == 'NER' and ranked_ne:
        tags = [t for t in tags if t in info.get('ner_values', ())]
    if info.get('semantic_hybrid') and channel == 'NER' and _hybrid_member(info, text, tree, ids):
        # S and blind requests still require actual lexical membership.
        return ([dict(kind=channel,value=t) for t in tags] +
                [lexical_feature(info, info.get('concept_name',name.rsplit('.',1)[-1]))])
    return [dict(kind=channel,value=tag or 'UNKNOWN') for tag in tags] or [dict(kind=channel,value='UNKNOWN')]


def ner_candidate_indices(text, tree, annotation, *, _validated=False):
    """SNIPS uses accepted constituents; other decoders retain their alignment policy."""
    from nlp_module.named_entity_recognition import RAW_PROTOCOLS, SNIPS_VIEWS, TRAINING_MC_VIEW
    if not _validated:
        validate_ner_annotation(text, annotation)
    if annotation.get('protocol') == TRAINING_MC_VIEW or annotation.get('protocol') in SNIPS_VIEWS:
        return set(tree_roc_types(tree, annotation))
    spans = {(t['start'], t['end']) for t in annotation['tokens'] if not annotation.get('exact_entity_spans_only') and
             t.get('ner_types') or t.get('ner','O')!='O'}
    from nlp_module.named_entity_recognition import PROTOCOL as DEFAULT
    details = annotation['unique_entities'] if annotation.get('protocol') in (DEFAULT,*RAW_PROTOCOLS) else annotation['entities']
    spans.update((e['start'], e['end']) for e in details)
    result = set()
    for lo, hi in spans:
        ids = tuple(i for i, (a, b) in enumerate(tree['spans']) if lo <= a < b <= hi)
        if ids and tree['spans'][ids[0]][0] == lo and tree['spans'][ids[-1]][1] == hi:
            result.add(ids)
    return result


def phrase_matches(text, tree, forms, *, exact=False, surface_key=None):
    """Index and look up token-aligned spans using the same surface policy."""
    surface_key = surface_key or (str if exact else normal)
    if not isinstance(forms, (list, tuple, str)):
        forms = tuple(forms)
    def find():
        if surface_key is str:
            wanted = set(forms)
        else:
            wanted = set(filter(None, map(surface_key, forms)))
        if not wanted:
            return ()
        spans, found = tree['spans'], []
        for start in range(len(spans)):
            for end in range(start + 1, len(spans) + 1):
                surface = text[spans[start][0]:spans[end - 1][1]]
                if surface_key is not str:
                    surface = surface_key(surface)
                if surface in wanted:
                    found.append((start, end, surface))
        return tuple(found)
    # Trees with identical token boundaries share lexical hits, not graph structure.
    boundaries = tuple(tuple(span) for span in tree['spans'])
    for start, end, surface in static_value('phrase_matches', (forms,), (text, boundaries, surface_key), find):
        yield list(range(start, end)), surface, surface


def matched_mwes(text, tree, resources):
    from learning_stage.MWE_detection import selected_mwes, merge_mwe_sources
    forms = resources['recognition']['mwes']
    from learning_stage.MWE_detection import SENTENCE_PROTOCOL
    if resources['recognition'].get('mwe_sentence_protocol') == SENTENCE_PROTOCOL:
        saved=tree.get('_sf_mwe_selection',{})
        if (saved.get('protocol') != SENTENCE_PROTOCOL or saved.get('text') != text or
                saved.get('vocabulary_sha256') != frozen_digest(forms)):
            raise ValueError('Bind complete sentence MWE-DF before graph/Atomic construction')
        return saved['rows']
    # Scan sentence spans once, not once for every vocabulary item.
    rows = [dict(indices=ids, lemma=normal(surface))
            for ids, surface, _ in phrase_matches(text, tree, forms)]
    return selected_mwes(merge_mwe_sources(text, tree, rows, source='kb', select_overlap=False))


def sf_candidate_blocks(question, tree, resources, *, ner=None, centre_spans=None,
                        pos_generalization=False, tree_ne=None, endpoint_parts=False):
    """Recognize whole-sentence candidates from the fixed Concept routes."""
    from nlp_module.constituency_tree import phrase_pool
    from nlp_module.named_entity_recognition import blind_annotation
    ner = blind_annotation(ner, schema=resources.get('schema'))
    from knowledge_base.Services_store import KNOWLEDGE_PROTOCOL
    knowledge = resources.get('recognition', {})
    if knowledge.get('protocol') != KNOWLEDGE_PROTOCOL:
        raise ValueError('Missing or stale recognition vocabulary; rebuild Learning for case-sensitive MAX/EXT')
    if knowledge['provenance']['schema_sha256'] != frozen_digest(resources['schema']):
        raise ValueError('Recognition knowledge/schema mismatch')
    channels = _recognition_channels(knowledge)
    if tree_ne is None:
        tree_ne = tree_roc_types(tree, ner)
    if tree_ne is not None:
        validate_ner_annotation(question['text'], ner)
    ner_pool = None
    candidates = []
    mwes = matched_mwes(question['text'], tree, resources)
    for name, info in sorted(knowledge['concepts'].items()):
        if 'regular' not in info['roles']:
            continue
        channel, enabled = channels[name]
        if not enabled:
            continue
        if channel == 'POS' and not pos_generalization:
            continue
        known = {tuple(ids): (surface, lemma) for ids, surface, lemma in
                 phrase_matches(question['text'], tree, info['forms'],
                                surface_key=member_surface_key(info))}
        lexical_only = channel is None
        if info.get('semantic_hybrid') and channel=='NER':
            forms, surface_key = _hybrid_lexicon(info)
            known.update({tuple(ids):(surface,other) for ids,surface,other in
                          phrase_matches(question['text'],tree,forms,surface_key=surface_key)})
        if lexical_only:
            ids_pool = sorted(known)
        elif channel == 'NER' and tree_ne is not None:
            # A residual member can still be a MAX centre without an admissible NE.
            ids_pool = sorted(tree_ne.keys() | known.keys())
        elif channel == 'POS' and info.get('concept_route_protocol'):
            ids_pool = sorted(phrase_pool(question['text'], tree))
        else:
            # Unseen values may match an actual parser constituent's learned
            # type. Do not use a known-form gate, or invent arbitrary substrings.
            spans = set(constituent_spans(tree)) | set(known)
            if channel == 'NER':
                if ner_pool is None:
                    validate_ner_annotation(question['text'], ner)
                    ner_pool = ner_candidate_indices(question['text'], tree, ner, _validated=True)
                spans.update(ner_pool)
            ids_pool = sorted(spans)
        if centre_spans is not None:
            ids_pool = [ids for ids in ids_pool if
                (tree['spans'][ids[0]][0], tree['spans'][ids[-1]][1]) in centre_spans['regular']]
        for ids in ids_pool:
            if not endpoint_parts and not allows_span(ids, mwes):
                continue
            if not lexical_only and not accepts_span(
                    info, question['text'], tree, ids, known=ids in known,
                    forms=known.get(ids, ()), ner=ner, _channel=(channel, enabled),
                    _validated_ner=tree_ne is not None or ner_pool is not None, tree_ne=tree_ne):
                continue
            candidates.append(dict(concept=name, indices=list(ids)))
    return candidates, mwes


def sf_units(question, tree, resources, leaves, ner=None, *, tree_ne=None):
    """One compatible context, shared by expanded and compact adapters."""
    from nlp_module.named_entity_recognition import blind_annotation
    ner = blind_annotation(ner, schema=resources.get('schema'))
    if tree_ne is None:
        tree_ne = tree_roc_types(tree, ner)
    channels = _recognition_channels(resources['recognition'])
    if any(channels[c['concept']] == ('NER', True) for c in leaves):
        validate_ner_annotation(question['text'], ner)
    units = []
    profiles = resources['recognition']['concepts']
    for c in leaves:
        features=centre_features(profiles,c['concept'],question['text'],tree,c['indices'],ner,
            _channel=channels[c['concept']], _validated_ner=True, tree_ne=tree_ne)
        for f in features:
            units.append(dict(id='regular:'+digest(c)[:24]+(':'+digest(f)[:12] if len(features)>1 else ''),
                kind='regular',**c,feature=f))
    return units


@lru_cache(maxsize=2048)
def _feature_key(kind, value):
    from knowledge_base.Services_read import key
    return key(dict(kind=kind, value=value))


def feature_key(feature):
    from knowledge_base.Services_read import key
    if (set(feature) == {'kind', 'value'} and
            all(isinstance(feature[k], str) and len(feature[k]) <= 256
                for k in ('kind', 'value'))):
        return _feature_key(feature['kind'], feature['value'])
    return key(feature)


def service_features(info, concept):
    """Expand one Cat on the R side only. S and blind requests still require actual hits."""
    channel = typed_channel(info)
    if channel is None:
        return [lexical_feature(info, concept)]
    features = [dict(kind=channel, value=t) for t in sorted(set(
        info.get(channel.lower() + '_values', []))) if t and t not in ('?', 'UNKNOWN', 'O')]
    if channel == 'NER' and info.get('concept_route') in ('NE+MAX', 'NE+EXT'):
        features.append(lexical_feature(info, concept))
    return features


def request_feature(info, concept, observable=None):
    channel = typed_channel(info)
    if channel is None:
        feature = lexical_feature(info, concept)
        if info.get('concept_route') and observable is not None and observable != feature:
            raise ValueError('Request centre does not match the observed lexical Concept')
        return feature
    if channel=='NER' and info.get('semantic_hybrid') and observable==lexical_feature(info, concept):
        return dict(observable)
    if not observable or observable.get('kind') != channel or not observable.get('value'):
        raise ValueError('Typed request requires a same-tree complete-span feature')
    return dict(kind=channel, value=observable['value'])


def hybrid_schema(schema):
    return any(i.get('recognition_channel') == 'NER_POS' for i in schema.values())


def channel_schema(schema, channel):
    if channel not in ('NER', 'POS'):
        raise ValueError('Expected one explicit Iset channel')
    result = deepcopy(schema)
    for info in result.values():
        route = validate_route(info)
        if info.get('recognition_channel') == 'NER_POS':
            policy = (SELECTED_TYPE_POLICY if route is not None or info.get('iset_selection_protocol') == ISET_SELECTION_PROTOCOL
                      else OCCURRENCE_FEATURE_POLICY)
            info.update(recognition_channel=channel, strict_selected_types=True, recognition_policy=policy)
            if route == 'NE+MAX' and info.get('max_fallback'):
                info['recognition_policy'] = 'member_list'
    return result


def matching_channel_schema(schema, channel):
    """Read-only channel view within one bounded matching operation.

    Keep channel_schema's independent mutable-copy contract for preparation.
    Matching only reads this view; track its fingerprint as well as the source
    so accidental edits cannot silently cross a cached operation boundary.
    """
    def build():
        result = channel_schema(schema, channel)
        # Account for this fixed view once before memo/fingerprint wrappers
        # borrow it. Do not repeatedly traverse its full induction metadata.
        share_static_inputs(result)
        return result
    result = static_value('matching_channel_schema', (schema,), channel, build)
    frozen_digest(result)
    return result


def uses_pos(view):
    import json
    return view['base']['kind'] == 'POS' or any(json.loads(d)['kind'] == 'POS' for d in view['deps'])


MATCH_CHANNELS = ('NER', 'POS')


def training_rows(data):
    """Accept Rasa examples or indexed rows. Never renumber supplied indices."""
    if isinstance(data, dict):
        data = data['rasa_nlu_data']['common_examples']
    if not isinstance(data, list):
        raise ValueError('Expected raw Training examples')
    result, seen = [], set()
    for i, raw in enumerate(data):
        row = deepcopy(raw)
        idx = row.setdefault('dataset_index', i)
        if type(idx) is not int or idx < 0 or idx in seen:
            raise ValueError('Invalid or duplicate original dataset index')
        seen.add(idx)
        text, intent = row.get('text'), row.get('intent')
        if not isinstance(text, str) or not text.strip() or not isinstance(intent, str) or not intent:
            raise ValueError('Each row requires source text and original intent')
        if not isinstance(row.get('entities'), list):
            raise ValueError('Original entity list required, even when empty')
        for a in row['entities']:
            lo, hi = a.get('start'), a.get('end')
            if not (type(lo) is int and type(hi) is int and 0 <= lo < hi <= len(text)
                    and isinstance(a.get('entity'), str) and a['entity']):
                raise ValueError('Invalid original annotation span or label')
            # Some corpora store a normalized value. Preserve it; offsets define surface.
        result.append(project_sentence_row(row))
    return result


def task_name(intent):
    return intent.removeprefix('atis_')


def validate_source_data(task, rows, schema, syntax, ner, bundle, *, hybrid, allow_multi_intent):
    from nlp_module.named_entity_recognition import validate_model_ner

    if not rows or any((not allow_multi_intent and '#' in row['intent']) or
            task not in {task_name(i) for i in row['intent'].split('#')} for row in rows):
        raise ValueError('SF preparation requires exactly one single-intent Task')
    if set(syntax) != {row['dataset_index'] for row in rows}:
        raise ValueError('Syntax must cover exactly the selected original indices')
    for row in rows:
        index = row['dataset_index']
        annotation = ner.get(index) if ner is not None else None
        if hybrid and annotation is None:
            raise ValueError(f'Missing raw NER for hybrid training row {index}')
        validate_model_ner(schema, annotation, text=ner_text(row) if annotation is not None else None)
        if (bundle.get('ner_provider') is not None and
                bundle.get('ner_sha256', {}).get(str(index)) != digest(annotation)):
            raise ValueError('Task NER differs from frozen global Concept details')
        if bundle.get('syntax_sha256', {}).get(str(index)) != digest(syntax[index]):
            raise ValueError('Task syntax differs from frozen global Concept details')
