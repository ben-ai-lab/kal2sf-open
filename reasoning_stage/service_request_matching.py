"""(6) Matching — match Requests against Service Rules and arbitrate their outputs."""

from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from knowledge_base.Services_read import digest, key
from nlp_module.NLP_stanza_toolkit import strip_terminal_punctuation
from reasoning_stage.Dependency_Conversion import SentenceGraph, blind_question
from rule_set_optimization.remove_hallucination_rules import (
    frozen_digest, graph_fingerprint, runtime_trusted,
    sentence_matching_cache, share_static_inputs, shared_digest, static_matching_cache, static_value,
)
from learning_stage.dependency_discovery import FEATURE_LAYERS, sf_feature_count
from learning_stage.concept_identification import matching_channel_schema, uses_pos
from knowledge_base.Services_read import PIPELINE_PROTOCOL
from weakref import WeakValueDictionary
import json
from functools import cached_property
from learning_stage.concept_identification import feature_key


GRAPH_PROTOCOL = 'rule-searched-basic-ud-syntax-v33'
MATCH_POLICY = 'one-feature-per-hop-v9'

_GRAPH_INPUTS = ('schema','recognition','endpoint_resources','boundary_task')

COVER_ARBITRATION = 'routed-post-binding-syntax-same-bio-feature-ascending-v8'
FEATURE_PRIORITY = ('feature_ascending',)
_LEXICAL_ROUTES = ('MAX', 'EXT')


def terminal_priority(row):
    """Prefer lexical results, then fewer features, at the same BIO."""
    return int(row.get('centre_route') not in _LEXICAL_ROUTES), row['active_layer']


def rule_priority(rule):
    return rule['condition_count']


def prioritize_answer(answer):
    """Apply the fixed Reasoning priorities to matched predictions."""
    suppressed = []
    candidates = answer.pop('terminal_candidates', answer['predictions'])
    chosen = selected_cover_outputs(candidates, suppressed=suppressed)
    chosen = _prefer_lexical_overlaps(chosen, suppressed)
    answer['predictions'] = _prefer_longer_lexical_spans(chosen, suppressed)
    priority = ['MAX_EXT_before_NE', *FEATURE_PRIORITY]
    answer['policy'].update(matching_priority=priority,
        same_BIO_arbitration='MAX_EXT_then_feature_all_best_ties',
        overlapping_BIO_arbitration='matched_MAX_EXT_before_NE',
        max_span_arbitration='longest_overlapping_MAX_EXT_keep_ties')
    answer['stage_audit']['reasoning_route_priority'] = dict(
        matching_priority=priority, same_BIO_only=False, suppressed_predictions=suppressed)
    return answer


def _prefer_longer_lexical_spans(predictions, suppressed):
    """Rank matched MAX and EXT together; a discarded span cannot veto a third."""
    def length(row):
        a, b = row['span']
        return b - a

    ranked = [p for p in predictions if p.get('centre_route') in _LEXICAL_ROUTES and p['labels']]
    if len(ranked) < 2:
        return predictions
    kept, dropped = [], set()
    for p in sorted(ranked, key=length, reverse=True):
        a, b = p['span']
        winners = [dict(span=q['span'], route=q['centre_route'], labels=q['labels']) for q in kept
                   if length(q) > b - a and a < q['span'][1] and q['span'][0] < b]
        if winners:
            dropped.add((a, b))
            suppressed.append(dict(span=p['span'], route=p['centre_route'], labels=p['labels'], branch=p['branch'],
                feature=p['active_layer'],
                reason='longer_overlapping_max_ext', winners=winners))
        else:
            kept.append(p)
    return [p for p in predictions if p.get('centre_route') not in _LEXICAL_ROUTES or tuple(p['span']) not in dropped]


def _prefer_lexical_overlaps(predictions, suppressed):
    """Only matched MAX/EXT centres can suppress an NE, never a dependency endpoint."""
    lexical = [p for p in predictions if p.get('centre_route') in _LEXICAL_ROUTES]
    if not lexical:
        return predictions
    kept = []
    for p in predictions:
        if p.get('centre_route') == 'NE':
            a, b = p['span']
            winners = [dict(span=q['span'], route=q['centre_route'], labels=q['labels'])
                       for q in lexical if a < q['span'][1] and q['span'][0] < b]
            if winners:
                suppressed.append(dict(span=p['span'], labels=p['labels'], branch=p['branch'],
                    feature=p['active_layer'],
                    reason='overlapping_max_ext_priority', winners=winners))
                continue
        kept.append(p)
    return kept


def selected_cover_outputs(predictions, *, suppressed=None, priority=terminal_priority):
    """Within each BIO retain all outputs tied at the highest priority."""
    best = {}
    for p in predictions:
        if p['labels']:
            span = tuple(p['span'])
            tier = priority(p)
            if span not in best or tier < best[span]:
                best[span] = tier
    kept = []
    for p in predictions:
        if not p['labels']:
            continue
        span = tuple(p['span'])
        winner = best[span]
        if priority(p) == winner:
            kept.append(p)
        elif suppressed is not None:
            suppressed.append(dict(span=list(p['span']), labels=p['labels'], branch=p['branch'],
                feature=p['active_layer'],
                reason='same_span_matching_priority', winning_priority=list(winner)))
    return kept


def _graph_identity(text,resources,syntax,ner,pos):
    protocol = GRAPH_PROTOCOL
    protocol += ':' + str(resources.get('boundary_task'))
    if 'endpoint_resources' in resources:
        protocol += ':' + frozen_digest(resources['endpoint_resources'])
    return graph_fingerprint(protocol,text,resources['schema'],resources['recognition'],syntax,ner,pos)

@lru_cache(maxsize=512)
def _proof_analysis_id(tid, kind, span, selected, assignments):
    # The public ID hashes exactly this tuple of integer/string fields, not
    # the rule, path, or frame. JSON encodes tuples and lists identically.
    return 'graph:' + digest((tid, kind, span, selected, assignments))


def validate_sf_rules(rules, schema):
    from learning_stage.dependency_discovery import complete_pattern, validate_atoms
    for rule in rules.values():
        if rule['target_kind'] != 'regular' or not rule['antecedents']:
            raise ValueError('Complete ordinary rules are required')
        source = rule['source_pattern']['deps']
        if (len(source) > 1 or rule['condition_count'] not in FEATURE_LAYERS
                or rule['condition_count'] != sf_feature_count(source)):
            raise ValueError('Inconsistent rule feature count')
        for view in rule['antecedents']:
            deps = validate_atoms(view['deps'])
            if (view['base']['kind'] not in ('CON', 'NER', 'POS')
                    or not complete_pattern(deps)
                    or sf_feature_count(view['deps']) != rule['condition_count']):
                raise ValueError('Incomplete rule or inconsistent feature count')


class _ProviderOrder(dict):
    """Resolve source order only for providers that actually match a sentence."""
    def __init__(self, rules):
        self.rules = rules

    def __missing__(self, pair):
        rid, identity = pair
        for ordinal, service in enumerate(self.rules[rid]['antecedents']):
            if id(service) == identity:
                self[pair] = ordinal
                return ordinal
        raise KeyError(pair)


def _root_provider_queries(resources, kind, layers, *, providers=None, compact_keys=False):
    """Compile only rule-side data; sentence details and DD stay outside."""
    queries = {}
    provider_order = _ProviderOrder(resources['rules'])
    ordered = sorted(resources['rules'].items()) if providers is None else providers
    for rid, rule in ordered:
        if rule['target_kind'] != kind or rule['condition_count'] not in layers:
            continue
        pattern = rule['source_pattern']
        for service in rule['antecedents']:
            view = antecedent(service) if 'output_concepts' in service else service
            if compact_keys:
                base = view['base']
                identity = base['kind'], base['value'], tuple(view['deps'])
            else:
                identity = key(view)
            if identity not in queries:
                queries[identity] = dict(view=view, providers=[])
            queries[identity]['providers'].append((rid, service, pattern))
    return queries, provider_order


class _RootQueryIndex:
    """One complete MC's fixed R, grouped once and compiled once per tier.

    No graph, prediction or gold label is retained here.
    The owning matching session checks that its resources remain unchanged.
    """
    def __init__(self, resources):
        self.resources = resources
        self.groups, self.queries = defaultdict(list), {}
        self.antecedents = {}
        for rid, rule in sorted(resources['rules'].items()):
            group = rule['target_kind'], rule['condition_count']
            self.groups[group].append((rid, rule))

    def get(self, resources, kind, layers):
        if resources is not self.resources:
            raise ValueError('Foreign root rule query index')
        token = kind, tuple(sorted(set(layers)))
        if token not in self.queries:
            providers = []
            for (target, feature), group in self.groups.items():
                if target == kind and feature in layers:
                    providers.extend(group)
            providers.sort()
            self.queries[token] = _root_provider_queries(resources, kind, layers,
                                                        providers=providers, compact_keys=True)
        return self.queries[token]

    def matching_index(self, resources, kind, layers):
        token = kind, tuple(sorted(set(layers)))
        queries, _ = self.get(resources, kind, layers)
        if token not in self.antecedents:
            self.antecedents[token] = AntecedentIndex({s:(kind, e['view']) for s,e in queries.items()})
        return self.antecedents[token]

    @cached_property
    def _slots_by_base(self):
        slots = defaultdict(set)
        for rule in self.resources['rules'].values():
            if rule['target_kind'] != 'regular':
                continue
            for service in rule['antecedents']:
                base = service['base']
                slots[key(base)].add(_route_slot(base, rule['target']))
        return slots

    def slots_at(self, bases):
        slots = set()
        for base in bases:
            slots.update(self._slots_by_base.get(base, ()))
        return slots

    def priorities(self, kind, layers):
        return sorted(feature for k, feature in self.groups if k == kind and feature in layers)


class _ProofFrame(dict):
    """Ordinary JSON frame, weakly shared while a live answer references it."""


class GraphContext:
    def __init__(self, text, resources, syntax, *, centres=None, pos_generalization=False,
                 ner=None):
        from nlp_module.NLP_stanza_toolkit import validate_sentence_syntax
        from nlp_module.named_entity_recognition import TRAINING_MC_VIEW, blind_annotation, validate_model_ner
        text = strip_terminal_punctuation(text)
        ner = blind_annotation(ner, schema=resources.get('schema'))
        validate_model_ner(resources['schema'], ner, text=text if ner is not None else None, allow_reasoning=True)
        def validate_syntax_input():
            validate_sentence_syntax(text, syntax)
        # All phases share this validation, not the sentence graph or its matches.
        static_value('matching_sentence_syntax', (syntax,), text, validate_syntax_input)
        question = blind_question(dict(text=text))
        self.reference_spans_used = centres is not None
        from learning_stage.MWE_detection import bind_sentence_mwes
        matching_trees = bind_sentence_mwes(text, syntax['trees'], resources)
        diagnostics = syntax.get('diagnostics', {})
        concept_da = diagnostics.get('blind_concept_da')
        boundary = diagnostics.get('concept_boundary_vote')
        if (ner or {}).get('protocol') == TRAINING_MC_VIEW:
            boundary = None
        self.graph = SentenceGraph(question, matching_trees, resources,
            centre_spans=centres, pos_generalization=pos_generalization, ner=ner,
            boundary_report=boundary,
            seed_ne_bios=frozenset(concept_da['seed_ne_bios']) if concept_da is not None else None)
        self.matches = lru_cache(maxsize=512)(self._matches)
        self._proof_frames = WeakValueDictionary()
        self.candidate_spans = defaultdict(set)
        self.centre_features = defaultdict(set)
        for graph in self.graph.graphs:
            spans = graph.tree['spans']
            for alternative in graph.alternatives:
                unit = alternative['unit']
                ids = unit['indices']
                span = spans[ids[0]][0], spans[ids[-1]][1]
                self.candidate_spans[unit['kind']].add(span)
                self.centre_features[unit['kind'], span].add(key(alternative['feature']))
        self.identity = _graph_identity(text, resources, syntax, ner, pos_generalization)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items()
                if k not in ('matches', '_proof_frames')}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.matches = lru_cache(maxsize=512)(self._matches)
        self._proof_frames = WeakValueDictionary()

    def release_query_cache(self):
        """Retain immutable S, not materialized query results or proofs."""
        self.matches.cache_clear()
        self._proof_frames.clear()
        for graph in self.graph.graphs:
            graph.feasible.cache_clear()
            graph._regular_dag.cache_clear()
            graph._edges.clear()
            graph._geometry.clear()
            graph._indexes.clear()

    def statistics(self):
        return dict(representation=GRAPH_PROTOCOL, trees=[dict(tree_id=g.tree['tree_id'],
            nodes=len({slot['indices'] for slot in g.slots}), role_slots=len(g.slots),
            concept_alternatives=len(g.alternatives)) for g in self.graph.graphs])

    def _matches(self, kind, serialized, excluded_spans=()):
        return self.graph.query(kind, json.loads(serialized), excluded_spans=excluded_spans)

    def proof(self, kind, g, record):
        selected, assignments = record['witness']
        tid = record['tree_id']
        identity = (tid,kind,tuple(record['span']),record['centre'],
                    tuple(selected),tuple(sorted(assignments.items())),
                    tuple(sorted(edge['raw'] for edge in record['edges'])))
        frame = self._proof_frames.get(identity)
        if frame is None:
            frame = _ProofFrame(g.matched_frame(record))
            identify = (_proof_analysis_id if len(selected) + len(assignments) <= 128
                        else _proof_analysis_id.__wrapped__)
            frame['analysis_id'] = identify(tid,kind,identity[2],identity[4],identity[5])
            self._proof_frames[identity] = frame
        return frame

    def root_matches(self, kind, resources, layers, *, excluded_spans=(), query_index=None, compact=False):
        flat = set() if compact else None
        grouped = defaultdict(dict)
        if query_index is None:
            queries, provider_order = _root_provider_queries(resources, kind, layers)
            indexed = None
            ordered = queries
        else:
            queries, provider_order = query_index.get(resources, kind, layers)
            index = query_index.matching_index(resources, kind, layers)
            indexed = self.graph.query_index(index, excluded_spans=excluded_spans)

            # Preserve provider order for tied matches and counterexample attribution.
            def first_provider(q):
                rid, service = queries[q]['providers'][0][:2]
                return rid, provider_order[rid, id(service)]

            ordered = sorted(indexed, key=first_provider)

        for serialized in ordered:
            entry = queries[serialized]
            view = entry['view']
            if indexed is None:
                found = self.matches(kind, serialized, excluded_spans)
            else:
                found = indexed.pop(serialized)
            if not found:
                continue
            providers = entry['providers']
            if compact:
                spans = {tuple(item['record']['span']) for item in found.values()}
                for rid, *_ in providers:
                    label = resources['rules'][rid]['target']
                    flat.update((*span, label, rid) for span in spans)
                continue

            for rid, service, pattern in providers:
                signature = key(dict(kind=kind, view=view, owner=None, dd_pattern=pattern))
                for item in found.values():
                    span = tuple(item['record']['span'])
                    match = grouped[span].setdefault(signature, dict(trees=set(), witnesses=[]))
                    match['trees'].update(item['trees'])
                    match['witnesses'].append((rid, service, view, item))
        if compact:
            return flat
        # The first tied witness determines counterexample attribution.
        for patterns in grouped.values():
            for p in patterns.values():
                p['witnesses'].sort(key=lambda w:(w[0],provider_order[w[0],id(w[1])]))
        return grouped

    def _position_hits(self, kind, rules, span, layer, patterns, needed):
        """Gather all tied labels and their supporting trees at this feature level."""
        slots = {}
        labels = set()
        winners = []
        witnesses = 0
        for signature, pattern in sorted(patterns.items()):
            trees = sorted(pattern['trees'])
            winners.append(dict(signature=signature, support=len(trees), tree_ids=trees))
            witnesses += len(pattern['witnesses'])
            for rid, service, view, item in pattern['witnesses']:
                label = rules[rid]['target']
                slot = (None, None)
                if needed is not None:
                    slot = _route_slot(view['base'], label)
                    if slot not in needed:
                        continue
                labels.add(label)
                emitted, hits = slots.setdefault(slot, (set(), []))
                emitted.add(label)
                for tid in sorted(item['trees']):
                    graph, record = item['proofs'][tid]
                    frame = self.proof(kind, graph, record)
                    deps = sorted(edge['raw'] for edge in record['edges'])
                    request = dict(target_kind=kind, base=frame['base'], deps=deps, condition_count=layer)
                    hits.append(dict(rule_id=rid, tree_id=tid, frame=frame, span=list(span),
                                     request=request, concept_request=view, concept_service=view,
                                     service_output_concepts=service.get('output_concepts', []),
                                     pattern_signature=signature))

        audit = dict(location=list(span), generated_request_witnesses=witnesses,
                     distinct_patterns=len(patterns), selection_policy=MATCH_POLICY,
                     winning_patterns=winners, labels=sorted(labels), matching_representation=GRAPH_PROTOCOL)
        return slots, audit

    def infer_root(self, kind, resources, layers, *, excluded_spans=(), query_index=None):
        centres = self.candidate_spans.get(kind, set()) - set(excluded_spans)
        pending = set(centres)
        results = defaultdict(list)
        rounds = []
        routed = kind == 'regular' and _routed_schema(resources)
        needed = {}
        if routed:
            index = query_index if query_index is not None else _RootQueryIndex(resources)
            for span in centres:
                needed[span] = index.slots_at(self.centre_features[kind, span])
                if not needed[span]:
                    pending.remove(span)

        rules = resources['rules']
        if query_index is None:
            priorities = matching_priorities(layers, (r for r in rules.values() if r['target_kind'] == kind))
        else:
            priorities = query_index.priorities(kind, layers)

        for layer in priorities:
            if not pending:
                break
            # Higher tiers exclude only centres, never dependency endpoints.
            excluded = tuple(sorted(self.candidate_spans[kind] - pending))
            grouped = self.root_matches(kind, resources, (layer,), excluded_spans=excluded,
                                        query_index=query_index)
            positions = []
            for span in sorted(pending):
                slots, audit = self._position_hits(kind, rules, span, layer, grouped.get(span, {}), needed.get(span))
                positions.append(audit)
                if not slots:
                    continue
                for (route, _), (labels, hits) in slots.items():
                    state = dict(span=list(span), active_layer=layer, labels=sorted(labels), active_matches=hits)
                    if route:
                        state['centre_route'] = route
                    results[span].append(state)
                # Each ROC route stops independently at its first successful tier.
                if routed:
                    needed[span].difference_update(slots)
                    if needed[span]:
                        continue
                pending.remove(span)

            audit = dict(phase='terminal', condition_count=layer, positions=positions)
            if routed:
                audit['independent_route_slots'] = True
            rounds.append(audit)

        predictions = []
        for span in sorted(results):
            predictions.extend(results[span])
        unmatched = [list(span) for span in sorted(centres - results.keys())]
        return predictions, rounds, unmatched


def _routed_schema(resources):
    # The task-wide ROC stamp is present on every profile of the SNIPS model.
    return 'sentence_roc_types' in next(iter(resources.get('schema', {}).values()), {})


def _route_slot(base, label, entries=None):
    if base['kind'] == 'NER':
        return 'NE', label
    if base['kind'] == 'CON' and base['value'].startswith('MCAT:'):
        return 'MAX', label
    if base['kind'] == 'CON' and base['value'].startswith('ECAT:'):
        return 'EXT', label
    return None, None  # Untyped centres share one tier.


def select_joint_predictions(predictions):
    suppressed = []
    kept = selected_cover_outputs(predictions, suppressed=suppressed, priority=lambda p: (p['active_layer'],))
    return kept, dict(policy=COVER_ARBITRATION,
        matching_priority=list(FEATURE_PRIORITY),
        tied_labels='all', suppressed_predictions=suppressed)


def empty_answer():
    return dict(status='answered', protocol=PIPELINE_PROTOCOL, predictions=[],
                unmatched_spans=[], request_rounds=[], stage_audit=dict(phases=[]), policy={})


def request_pairs(graphs, rounds, matches):
    """Group identical DT witnesses within one matching pass, before NER arbitration."""
    visited = defaultdict(set)
    for level in rounds:
        for pos in level['positions']:
            visited[tuple(pos['location'])].add(level['condition_count'])
    pairs = {q: set() for g in graphs for q in g.requests_at('regular', visited)}
    for row in matches:
        for hit in row['active_matches']:
            view = hit['concept_request']
            base = view['base']
            dep = next(iter(view['deps']), '')
            key = (*row['span'], base['kind'], base['value'], dep)
            pairs[key].add(hit['rule_id'])
    return [(q, sorted(ids)) for q, ids in sorted(pairs.items())]


def channel_match(text, resources, syntax, phase, previous, *, ner, context, query_index,
                  retain_terminal_candidates=False, requests=None):
    if context.identity != _graph_identity(text, resources, syntax, ner, True):
        raise ValueError('Stale or foreign sentence graph')
    current, rounds, unmatched = context.infer_root('regular', resources, FEATURE_LAYERS, query_index=query_index)
    if requests is not None and rounds:
        requests.extend(request_pairs(context.graph.graphs, rounds, current))
    current = [dict(p, branch='regular', rso_stage=phase['index'], recognition_channel=phase['channel'])
               for p in current]
    candidates = list(previous.get('terminal_candidates', previous['predictions'])) + current
    predictions, selection = select_joint_predictions(candidates)
    phase_audit = dict(index=phase['index'], name=phase['name'], channel=phase['channel'],
        candidate_scope='annotated_centres' if context.reference_spans_used else 'sentence',
        graph=context.statistics(), span_selection=selection)
    reference_spans_used = previous['policy'].get('reference_spans_used', False) or context.reference_spans_used
    result = dict(status='answered', protocol=PIPELINE_PROTOCOL, predictions=predictions,
        unmatched_spans=[list(s) for s in sorted({tuple(s) for s in unmatched} -
            {tuple(p['span']) for p in predictions})],
        request_rounds=previous['request_rounds'] + [dict(r, rso_stage=phase['index']) for r in rounds],
        stage_audit=dict(phases=previous['stage_audit']['phases'] + [phase_audit]),
        policy=dict(phase_order=[p['name'] for p in matching_channels()], matching_policy=MATCH_POLICY,
            matching_priority=selection['matching_priority'],
            output_priority=COVER_ARBITRATION,
            same_BIO_arbitration='feature_all_best_ties',
            reference_labels_used=False, reference_spans_used=reference_spans_used,
            full_blind_evaluation=not reference_spans_used,
            span_selection=selection['policy'], same_priority_different_labels='all_retained_for_MC'))
    if phase['index'] < matching_channels()[-1]['index'] or retain_terminal_candidates:
        result['terminal_candidates'] = candidates
    return result


def channel_graph_inputs(resources,channel):
    """The indexed Learning scan and full MC/Reasoning see identical endpoints."""
    def inputs(ch):
        return matching_channel_schema(resources['schema'],ch),resources['recognition'][ch]
    schema,rec = inputs(channel)
    result = dict(schema=schema,recognition=rec,boundary_task=resources.get('boundary_task'))
    if channel == 'POS':
        ns,nr = inputs('NER')
        result['endpoint_resources'] = static_value('sf_endpoint_recognition',(ns,nr),(),
                                                    lambda:dict(schema=ns,recognition=nr))
    return result


def channel_resources(resources, channel):
    from knowledge_base.Services_store import seal_sf_services
    graph_inputs = channel_graph_inputs(resources, channel['channel'])
    schema, recognition = graph_inputs['schema'], graph_inputs['recognition']
    rules = {rid:r for rid,r in resources['rules'].items()
             if r['recognition_channel'] == channel['channel']}
    pack = resources['services']
    endpoints = (graph_inputs['endpoint_resources'],) if 'endpoint_resources' in graph_inputs else ()
    share_static_inputs(schema)
    arbitration = resources.get('output_arbitration')
    def build():
        return dict(graph_inputs, rules=rules, output_arbitration=arbitration,
            services=seal_sf_services(rules, schema, provenance=pack['provenance'],
                dd_distribution=pack['dd_distribution']))
    return static_value('matching_channel_resources',
        (schema, recognition, *endpoints, pack['provenance'], pack['dd_distribution'], *rules.values()),
        (channel['index'], arbitration, graph_inputs.get('boundary_task'), tuple(rules)), build)


def validate_resources(resources):
    from knowledge_base.Services_read import validate_sf_services, PIPELINE_PROTOCOL
    if resources.get('matching_protocol') != PIPELINE_PROTOCOL:
        raise ValueError('Model requires complete candidate rules; rerun Learning')
    if resources.get('output_arbitration') != COVER_ARBITRATION:
        raise ValueError('Model uses a different matching priority; rerun Learning')
    validate_sf_services(resources)
    validate_sf_rules(resources['rules'], resources['schema'])
    for rule in resources['rules'].values():
        channel = rule['recognition_channel']
        for view in rule['antecedents']:
            types = [view['base']['kind']] + [json.loads(d)['kind'] for d in view['deps']]
            if (channel not in ('NER','POS') or channel == 'NER' and 'POS' in types
                    or channel == 'POS' and ('NER' in types or not uses_pos(view))):
                raise ValueError('Rule antecedents do not match their recognition channel')
    return resources


def matching_channels():
    # Recognition channels share one final BIO comparison, not separate RSO stages.
    from learning_stage.concept_identification import MATCH_CHANNELS
    return [dict(index=n, hierarchy=1, name='ordinary_'+name, channel=name, kinds=('regular',))
            for n,name in enumerate(MATCH_CHANNELS, 1)]


@contextmanager
def complete_matching_session(resources):
    """Validate the model once and share its rule indexes across sentences."""
    with static_matching_cache():
        share_static_inputs(resources['services']['dd_distribution'], resources['schema'], resources['recognition'])
        validate_resources(resources)
        original = None if runtime_trusted() else shared_digest(resources)
        phases = matching_channels()
        packs = [channel_resources(resources, phase) for phase in phases]
        try:
            yield session_predictor(resources, phases, packs)
        finally:
            if original is not None and shared_digest(resources) != original:
                raise ValueError('Complete-R matching mutated frozen resources')


def _validate_matching_syntax(resources, syntax, ner):
    from nlp_module.named_entity_recognition import TRAINING_MC_VIEW, require_training_mc
    if 'syntax_parser_identity' not in resources:
        return
    diagnostics = syntax.get('diagnostics', {})
    training = (ner or {}).get('protocol') == TRAINING_MC_VIEW
    if training:
        require_training_mc()
    elif resources.get('reasoning_concept_da') and 'blind_concept_da' not in diagnostics:
        raise ValueError('New SNIPS model requires blind Concept DA before matching')

    if diagnostics.get('parser_identity') != resources['syntax_parser_identity']:
        raise ValueError('Syntax parser identity does not match the Learning model')
    if training:
        return
    plan = diagnostics.get('mwe_da_df', {}).get('plan', {})
    if (diagnostics.get('gold_annotations_used') is not False
            or diagnostics.get('training_filters_applied') is not False
            or plan.get('constraint_scope') == 'training'):
        raise ValueError('Cover model requires matching blind syntax; do not reuse another backend or training DA')


def session_predictor(resources, phases, packs, *, select_rules=None):
    """Run the same matcher with resident rules or an indexed per-sentence subset."""
    from nlp_module.named_entity_recognition import blind_annotation, validate_model_ner

    root_indexes = {}

    @sentence_matching_cache()
    def infer(text, syntax, *, ner, index=None, retain_terminal_candidates=False, requests=None):
        text = strip_terminal_punctuation(text)
        ner = blind_annotation(ner, schema=resources.get('schema'))
        validate_model_ner(resources['schema'], ner, text=text, allow_reasoning=True)
        _validate_matching_syntax(resources, syntax, ner)
        answer = empty_answer()
        for phase, current in zip(phases, packs):
            index_key = phase['index']
            static = {k: current[k] for k in _GRAPH_INPUTS if k in current}
            context = GraphContext(text, static, syntax, ner=ner, pos_generalization=True)
            if select_rules is not None:
                rules = select_rules(index_key, context.graph)
                current = dict(current, rules=rules)
                root_indexes[index_key] = _RootQueryIndex(current)
            elif current['rules'] and index_key not in root_indexes:
                root_indexes[index_key] = _RootQueryIndex(current)
            answer = channel_match(text, current, syntax, phase, answer, ner=ner,
                context=context, query_index=root_indexes.get(index_key),
                retain_terminal_candidates=retain_terminal_candidates, requests=requests)
        return answer

    return infer


def match_sequences(infer, text, syntax, ner, report):
    """Match each distinct group in isolation for both centres and dependency endpoints."""
    from .ner_conflict_resolution import sequence_inputs, select_sequences

    def run(members):
        # Keep the sentence's syntax and lexical routes, but neither centres nor
        # dependency endpoints may borrow an NE from a different native path.
        spans = defaultdict(list)
        for bio, tag in members:
            spans[bio].append(tag)
        spans = dict(spans)
        vote = dict(report, matching_ne_spans=spans)
        diagnostics = dict(syntax['diagnostics'], blind_role_vote=vote, concept_boundary_vote=vote)
        return infer(text, dict(syntax, diagnostics=diagnostics), ner=dict(ner, blind_role_vote=vote),
                     retain_terminal_candidates=True)

    matches = [(members, ranks, run(members)) for members, ranks in sequence_inputs(report).items()]
    def resolve(candidates):
        return _prefer_lexical_overlaps(selected_cover_outputs(candidates), [])

    return select_sequences(ner, report, matches, lambda: run(()), resolve)


def infer_two_round(text, resources, syntax, *, ner, session=None):
    from contextlib import nullcontext
    with (complete_matching_session(resources) if session is None else nullcontext(session)) as infer:
        report = (ner or {}).get('blind_role_vote', {})
        if 'ne_checks' in report:
            answer = match_sequences(infer, text, syntax, ner, report)
        else:
            answer = infer(text, syntax, ner=ner, retain_terminal_candidates=True)
        return prioritize_answer(answer)


def matching_priorities(layers, rules):
    """Independent first, then one hop and two hops."""
    return sorted({rule_priority(rule)
                   for rule in rules if rule['condition_count'] in layers})


def antecedent(view):
    """Output metadata never participates in the matching key."""
    return dict(base=view['base'], deps=view['deps'])


def service_outputs(rule, view):
    # Concepts identify antecedents, not a replacement for the learned Set
    # conclusion. A POS match likewise cannot change the rule's output SN.
    from learning_stage.concept_identification import rule_outputs
    return rule_outputs(rule)


class AntecedentIndex:
    def __init__(self, queries):
        # Each key is a complete one-hop or two-hop path.
        self.by_base = {}
        self.queries = queries
        from reasoning_stage.Dependency_Conversion import _check_query_shape
        for identity, (kind, view) in queries.items():
            _check_query_shape(view['deps'])
            base_key = feature_key(view['base'])
            independent, branches = self.by_base.setdefault((kind, base_key), ([], {}))
            deps = tuple(view['deps'])
            if not deps:
                independent.append(identity)
            else:
                branches.setdefault(deps[0], []).append(identity)

    def candidates(self, base, available):
        """Visit present S dependencies; do not enumerate all S combinations."""
        independent, branches = self.by_base[base]
        yield from independent
        paths = available if len(available) < len(branches) else branches
        for path in paths:
            if path in available:
                yield from branches.get(path, ())

    def needs_edges(self, base):
        return bool(self.by_base[base][1])

    def patterns(self, base, available):
        for ident in self.candidates(base, available):
            yield ident,self.queries[ident][1]['deps']
