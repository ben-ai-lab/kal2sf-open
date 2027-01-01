"""BIO, DA (Learning) and BIO tagging, DA (Reasoning)."""

from __future__ import annotations
from collections import defaultdict
from contextlib import ExitStack
import re
from nlp_module.NLP_stanza_toolkit import backend_identity, K_BEST
from copy import deepcopy
from knowledge_base.Services_read import digest


DEFAULT_INITIAL_K_BEST = DEFAULT_MAX_K_BEST = K_BEST
MIN_PASSING_TREES = 1
ADAPTIVE_TREE_STEPS = (K_BEST,)
ADAPTIVE_TREE_PROTOCOL = f'direct-basic-ud-exact-single-root-top{K_BEST}-v2'
TRAINING_DA_PROTOCOL = 'hsa-sets-mwe-longest-first-v3'


# ═══════════════════════════════════════════════════════════════
# HSA Set-based 生成约束
# ═══════════════════════════════════════════════════════════════


MWE_DA_PROTOCOL = 'mwe-longest-first-da-verified-v6'
PLAN_PROTOCOL = 'llm-mwe-longest-first-v10'


def build_set_generation_constraints(
    sentence: str,
    hsa_sets: list[dict],
) -> list[dict]:
    """把当前句子的 Atomic、root-only 和 distinct-root 转成生成约束。

    HSA 的 type=set 包含 root-only 与 distinct-root，保留完整 SN。
    Complex 内的多词 Atomic 仍约束其自身跨度；Complex 的整段跨度
    不作为生成约束。同根多次出现或交错的 Complex 不必成为成分。
    MWE 由同一模块中的词表匹配提供约束；这里不查询知识库或改变 HSA。

    返回值在解析层作为硬约束；生成后不再执行重复的 DF 筛选。
    """
    words = list(re.finditer(r"\S+", sentence))
    constraints = []
    seen = set()
    for item in hsa_sets:
        if item.get("type") not in ("atomic", "set"):
            continue
        indices = sorted(set(item.get("indices", [])))
        if (
            len(indices) < 2
            or indices[0] < 0
            or indices != list(range(indices[0], indices[-1] + 1))
        ):
            continue
        start = int(item.get("start_char", item.get("start", -1)))
        end = int(item.get("end_char", item.get("end", -1)))
        if start < 0 or end <= start:
            # Compatibility path for older whitespace-coordinate caches.
            if indices[-1] >= len(words):
                continue
            start = words[indices[0]].start()
            end = words[indices[-1]].end()
        key = (start, end)
        if key in seen:
            continue
        seen.add(key)
        constraints.append({
            "start": start,
            "end": end,
            "few_shot_name": item.get("few_shot_name", ""),
        })
    return constraints


def _compatible_concept_groups(constraints):
    """One deterministic partition, not a product of competing span choices."""
    groups=[]
    for c in sorted(constraints,key=lambda v:(v['start'],-v['end'])):
        a,b=c['start'],c['end']
        for group in groups:
            if all(not (p['start']<a<p['end']<b or a<p['start']<b<p['end']) for p in group):
                group.append(c)
                break
        else:groups.append([c])
    return groups


def align_weather_articles(text, ner):
    """Apply the article convention to surviving BIOs, preserving native NER and GVC details."""
    report = ner['blind_role_vote']
    shifts = {}
    for m in re.finditer(r'(?<!\w)(the|The|THE)\s+(?=\S)', text):
        following = text[m.end()]
        if m[1] != 'the' or following.islower():
            shifts[m.end()] = m.start()
        elif following.isupper():
            shifts[m.start()] = m.end()

    changes = {}
    for bio in report['winners']:
        start, end = map(int, bio.split(':'))
        if start in shifts and shifts[start] < end:
            changes[bio] = f'{shifts[start]}:{end}'
    if not changes:
        return ner

    def aligned(bio):
        return changes.get(bio, bio)

    def merge(rows):
        combined = defaultdict(set)
        for bio, values in rows.items():
            combined[aligned(bio)].update(values)
        return {bio: sorted(values) for bio, values in combined.items()}

    # A rejected type must not reappear when two boundaries coincide.
    active = report['active_centres']
    source = report.get('matching_ne_spans', ner['span_types'])
    eligible = {bio: [t for t in tags if 'NE:' + t in active[bio]]
                for bio, tags in source.items() if bio in active}
    winners = merge(report['winners'])
    candidates = sorted({aligned(bio) for bio in report['candidate_bios']})
    contested = {aligned(row['bio']) for row in report['boundaries'] if row['contested']}
    vote = dict(report, article_bios=changes, winners=winners, active_centres=merge(active),
                matching_ne_spans=merge(eligible), candidate_bios=candidates,
                boundaries=[dict(bio=b, kept=b in winners, contested=b in contested) for b in candidates])
    # An NE displaced by a lexical centre at the adjusted BIO is not a failure.
    for bio, centres in vote['active_centres'].items():
        if any(c.startswith(('MCAT:', 'ECAT:')) for c in centres):
            vote['matching_ne_spans'].pop(bio, None)
    return dict(ner, blind_role_vote=vote)


def bio_tagging_da(text, seed, model, ner):
    """Plan joint DA on raw token boundaries. No parsing or new recognition here."""
    if not model['resources'].get('reasoning_concept_da'):
        return None
    from nlp_module.named_entity_recognition import SNIPS_REASONING_VIEW
    if not ner or ner.get('protocol') != SNIPS_REASONING_VIEW:
        raise ValueError('Concept DA requires blind sentence NE')
    diag = seed['diagnostics']
    if (diag.get('gold_annotations_used') is not False or diag.get('training_filters_applied') is not False
            or 'blind_concept_da' in diag or 'mwe_da_df' in diag):
        raise ValueError('Joint DA requires the original blind seed, not training or previous DA')
    if diag.get('parser_identity') != model['resources']['syntax_parser_identity']:
        raise ValueError('Wrong blind seed parser identity')

    source = _mwe_source(text, seed['trees'], model_vocabulary(model), frozen_vocabulary=True)
    groups, singles, eligible = _concept_constraints(seed['trees'][0]['spans'], ner['blind_role_vote'])
    branches = []
    for group in groups or [[]]:  # A sentence without multiword Concepts may still have MWEs.
        # Single tokens protect their BIO but never constrain the dependency parser.
        plan = _select_plan(source, concept_spans=group + singles)
        branches.append((_merge_spans(group, plan['constraints']), plan))
    return branches, eligible


def _concept_constraints(spans, report):
    """Use accepted BIOs after article alignment, before MWE selection."""
    starts = {a: i for i, (a, _) in enumerate(spans)}
    ends = {b: i for i, (_, b) in enumerate(spans)}
    constraints, singles, eligible = [], [], set()
    for bio in report['winners']:
        a, b = map(int, bio.split(':'))
        if a not in starts or b not in ends:
            continue
        centres = report['active_centres'][bio]
        if any('NE:' + tag in centres for tag in report['matching_ne_spans'].get(bio, ())):
            eligible.add(bio)
        if starts[a] < ends[b]:
            constraints.append(dict(start=a, end=b))
        elif starts[a] == ends[b]:
            singles.append(dict(start=a, end=b))
    return _compatible_concept_groups(constraints), singles, eligible


def analyze_with_adaptive_tree_generation(
    sentence: str,
    *,
    filter_sentence: str,
    hsa_sets: list[dict],
    client,
    max_k_best: int = DEFAULT_MAX_K_BEST,
    initial_k_best: int = DEFAULT_INITIAL_K_BEST,
    parser_constraints: list[dict] | None = None,
    mwe_constraints: list[dict] | None = None,
) -> dict:
    """Decode at most the requested number of distinct direct dependency trees.

    Smaller budgets are supported for diagnostics. Only parser_constraints
    affect generation; the metadata arguments do not invoke a second tree filter.
    """
    if not 1 <= int(initial_k_best) <= int(max_k_best) <= DEFAULT_MAX_K_BEST:
        raise ValueError(f'Tree budgets require 1 <= initial <= maximum <= {DEFAULT_MAX_K_BEST}')
    max_k_best, initial_k_best = int(max_k_best), int(initial_k_best)

    from nlp_module.NLP_stanza_toolkit import analyze_text

    def run(k_best: int) -> dict:
        analysis = analyze_text(
            sentence,
            client=client,
            k_best=k_best,
            parser_constraints=parser_constraints,
        )
        if parser_constraints:
            info = analysis.get('parser_constraint_info', {})
            if (info.get('fallback_used') is not False
                    or info.get('transport') != 'stanza_direct_dependency_portals'
                    or info.get('requested') != len(parser_constraints)):
                raise RuntimeError('DA constraints were not applied; refusing unconstrained training trees')
        return analysis

    levels = [initial_k_best]  # A fixed sample/search union, not progressively larger SuPar charts.

    steps = []
    for level in levels:
        analysis = run(level)
        rows = analysis.get("sentences", [])
        trees = rows[0].get("trees", []) if rows else []
        # The decoder already deduplicates labelled trees; keep the stopping rule
        # correct for other adapters too, without treating repeated IDs as votes.
        distinct_passing = {tuple(map(tuple,t['dep_edges'])) for t in trees}
        steps.append({
            "requested_k_best": level,
            "generated_count": len(trees),
            "passing_count": len(distinct_passing),
            "passing_rows_before_dedup": len(trees),
            "admission_stats": dict(n_total=len(trees), n_admitted=len(trees), df_applied=False),
            "dependency_conversion_audit": analysis.get('dependency_conversion_audit'),
            "raw_sample_count": (
                rows[0].get("kbest_info", {}).get("raw_kbest_count", len(trees))
                if rows else 0
            ),
        })
        if len(distinct_passing) >= MIN_PASSING_TREES:
            break

    analysis["adaptive_tree_generation_info"] = {
        "initial_k_best": initial_k_best,
        "initial_generated_count": steps[0]["generated_count"],
        "initial_passing_count": steps[0]["passing_count"],
        "initial_admission_stats": steps[0]["admission_stats"],
        "df_applied": False,
        "parser_backend": analysis.get("parser_backend", "corenlp_pcfg"),
        "parser_identity": analysis.get('parser_identity'),
        "generation_protocol": ADAPTIVE_TREE_PROTOCOL,
        "minimum_passing_trees": MIN_PASSING_TREES,
        "candidate_budget_semantics": "top_distinct_native_dependency_head_trees",
        "stop_reason": "target_reached" if steps[-1]['passing_count'] >= MIN_PASSING_TREES else "maximum_reached",
        "requested_levels": levels,
        "steps": steps,
        "single_tree_backend": False,
        "escalated_to_max": len(steps) > 1 and steps[-1]["requested_k_best"] == max_k_best,
        "max_k_best": max_k_best,
        "final_requested_k_best": steps[-1]["requested_k_best"],
        "final_generated_count": steps[-1]["generated_count"],
        "final_passing_count": steps[-1]["passing_count"],
        "parser_constraint_info": analysis.get('parser_constraint_info', {}),
        "dependency_conversion_audit": analysis.get('dependency_conversion_audit'),
    }
    return analysis


def prepare_training_syntax(rows, syntax_by_index, *, parser_config=None, on_sentence=None,
                            mwes_by_index, registry=None,
                            retain_results=True, parser_client=None):
    """Run training HSA → constrained DA before Concept/POS induction/freezing.

    Reuse saved trees with no multiword constraint, or with matching DA details.
    Older unconstrained multiword trees must be regenerated.
    Return a new mapping; the caller owns its output artifact and original caches.
    An optional live parser_client remains caller-owned. Reusing it shares only
    the same sentence's lexical/neural scores; DA constraints still apply.
    """
    if not retain_results and on_sentence is None:
        raise ValueError('Streaming training syntax requires a result consumer')
    from learning_stage.concept_identification import (
        analyze_hierarchical_structure,
        build_registry_from_syntax,
    )
    from nlp_module.NLP_stanza_toolkit import ParserConfig, materialize_sentence_syntax, syntax_token_records as token_records, validate_sentence_syntax
    if not rows or set(syntax_by_index) != {row['dataset_index'] for row in rows}:
        raise ValueError('Training DA requires saved syntax for every training row, and no other rows')
    if set(mwes_by_index) != set(syntax_by_index):
        raise ValueError('MWE DA requires a result for each training sentence')
    registry = build_registry_from_syntax(rows, syntax_by_index) if registry is None else registry
    result = {}
    config = ParserConfig(**parser_config) if parser_config is not None else None
    with ExitStack() as stack:
        client = parser_client
        for row in rows:
            index, text = row['dataset_index'], row['text']
            saved = validate_sentence_syntax(text, syntax_by_index[index])
            tokens = ({'token_records': token_records(text, saved['trees'][0])}
                      if saved['trees'] else None)
            hsa = analyze_hierarchical_structure(text, row['entities'],
                token_analysis=tokens, registry=registry)
            mwes = align_training_mwes(text, saved['trees'], mwes_by_index[index])
            forms = vocabulary_from_sources(mwes)
            old_plan = saved['diagnostics'].get('mwe_da_df', {}).get('plan')
            # Even a one-token SV has a boundary, but it needs no parser constraint.
            training_spans = [dict(start=sv['start'], end=sv['end']) for sv in row['entities']]
            if old_plan is None:
                plan = freeze_plan(text, saved['trees'], forms, mwes, frozen_vocabulary=True,
                                   training_spans=training_spans)
            else:
                plan = validate_plan(text, old_plan, forms)
                if (plan['constraint_scope'] != 'training' or
                        plan['candidates'] != mwes or plan['da_df_set_spans'] != training_spans):
                    raise ValueError('Changed Set exclusions require original pre-DA syntax')
            set_constraints = build_set_generation_constraints(text, hsa)
            mwe_constraints = plan['constraints']
            constraints = _merge_spans(set_constraints, mwe_constraints)
            signature = digest([{'start': c['start'], 'end': c['end']} for c in constraints])
            previous = saved['diagnostics'].get('training_da', {})
            from nlp_module.NLP_stanza_toolkit import STANZA_DA, backend_identity
            wanted_backend = config.backend if config is not None else STANZA_DA
            backend_matches = (saved['diagnostics'].get('parser_backend', 'corenlp_pcfg') == wanted_backend
                and saved['diagnostics'].get('parser_identity') == backend_identity())
            mwe_matches = (previous.get('mwe_constraints', []) == mwe_constraints
                and (not mwe_constraints or previous.get('mwe_da_protocol') == MWE_DA_PROTOCOL))
            generation = saved['diagnostics'].get('adaptive_tree_generation_info', {})
            policy_matches = (generation.get('generation_protocol') == ADAPTIVE_TREE_PROTOCOL
                and generation.get('minimum_passing_trees') == MIN_PASSING_TREES
                and generation.get('initial_k_best') == (config.k_best if config else DEFAULT_INITIAL_K_BEST)
                and generation.get('max_k_best') == DEFAULT_MAX_K_BEST)
            reusable = (policy_matches and backend_matches and mwe_matches and bool(saved['trees']) and (
                (not constraints and not previous.get('applied')) or (
                    previous.get('protocol') == TRAINING_DA_PROTOCOL
                    and previous.get('constraints_sha256') == signature
                    and previous.get('generation_protocol') == ADAPTIVE_TREE_PROTOCOL
                    and previous.get('applied') is True
                    and previous.get('parser_constraint_info', {}).get('fallback_used') is False
                    and (config is None or (
                        previous.get('parser_classpath') == config.classpath
                        and saved['diagnostics'].get('adaptive_tree_generation_info', {}).get(
                            'initial_k_best') == config.k_best)))))
            if reusable:
                syntax = saved
            else:
                if config is None:
                    raise ValueError(f'Training #{index} needs DA before Concept freezing; '
                                     'supply parser_config and use the emitted training_syntax.json.gz')
                if client is None:
                    from nlp_module.NLP_stanza_toolkit import build_parser_client
                    client = stack.enter_context(build_parser_client(
                        k_best=config.k_best, enable_parser_constraints=True, enable_ner=False,
                        threads=1, backend=config.backend, classpath=config.classpath,
                        endpoint=config.endpoint, timeout_ms=config.timeout_ms,
                        memory=config.memory, start_server=config.start_server))
                if not getattr(client, '_kal2sf_parser_constraints_enabled', False):
                    raise RuntimeError('Training DA adapter unavailable: ' + str(
                        getattr(client, '_kal2sf_parser_constraints_error', None)))
                analysis = analyze_with_adaptive_tree_generation(text, filter_sentence=text,
                    hsa_sets=hsa, client=client, initial_k_best=config.k_best,
                    max_k_best=max(config.k_best, DEFAULT_MAX_K_BEST), parser_constraints=constraints,
                    mwe_constraints=mwe_constraints)
                generation = analysis['adaptive_tree_generation_info']
                syntax = materialize_sentence_syntax(text, analysis, classpath=config.classpath,
                    backend_sha256=digest({'adapter': TRAINING_DA_PROTOCOL,
                        'classpath': config.classpath, 'generation_protocol': ADAPTIVE_TREE_PROTOCOL,
                        'backend': config.backend, 'identity': analysis.get('parser_identity'),
                        'constraints_sha256': signature}),
                    diagnostics=dict(gold_annotations_used=bool(set_constraints),
                        parser_backend=config.backend, parser_identity=analysis.get('parser_identity'),
                        training_filters_applied=True, candidate_policy='all_returned_DA_candidates',
                        adaptive_tree_generation_info=generation,
                        training_da=dict(protocol=TRAINING_DA_PROTOCOL,
                            mwe_da_protocol=MWE_DA_PROTOCOL if mwe_constraints else None,
                            mwe_constraints=mwe_constraints,
                            generation_protocol=ADAPTIVE_TREE_PROTOCOL,
                            constraints_sha256=signature, applied=bool(constraints),
                            parser_classpath=config.classpath,
                            parser_constraint_info=analysis.get('parser_constraint_info', {}))))
            if not reusable or old_plan is None:
                syntax = seal_syntax(text,syntax,plan,generation=syntax['diagnostics'].get('training_da',{}))
            stats = dict(n_total=len(syntax['trees']), n_admitted=len(syntax['trees']), df_applied=False)
            if retain_results:
                result[index] = syntax
            if on_sentence is not None:
                on_sentence(index, syntax, dict(reused=reusable, constraints=constraints,
                    filter_stats=stats, admitted_tree_count=len(syntax['trees']), mwe_constraints=mwe_constraints))
            if not retain_results:
                del syntax, saved
    return result


# MWE vocabulary, occurrence selection and joint Set/MWE constraints.
def partition_mwe_constraints(set_constraints, mwe_constraints):
    """Keep an overlapping MWE only if it fits inside every BIO it touches."""
    sets = sorted({(c['start'], c['end']) for c in set_constraints})
    for a, b in sets + [(c['start'], c['end']) for c in mwe_constraints]:
        if type(a) is not int or type(b) is not int or not 0 <= a < b:
            raise ValueError('Invalid DA character span')
    active, excluded = [], []
    for row in mwe_constraints:
        a, b = row['start'], row['end']
        conflicts = [(c, d) for c, d in sets
                     if a < d and c < b and not (c <= a and b <= d)]
        if conflicts:
            excluded.append(dict(constraint=deepcopy(row),
                                 crossing_sets=[dict(start=c, end=d) for c, d in conflicts],
                                 reason='MWE_crosses_or_covers_BIO'))
        else:
            active.append(deepcopy(row))
    return active, excluded


def build_mwe_generation_constraints(sentence, occurrences, token_data):
    """Convert complete MWE token spans to the original character coordinates."""
    result = {}
    for row in occurrences:
        ids = row['indices']
        if len(ids) < 2 or list(ids) != list(range(ids[0], ids[-1] + 1)):
            raise ValueError('MWE requires a complete contiguous token span')
        selected = token_data[ids[0]:ids[-1] + 1]
        start, end = selected[0]['start_char'], selected[-1]['end_char']
        surface = sentence[start:end]
        expected = row.get('surface_phrase', row.get('phrase', row.get('lemma_signature', row.get('lemma'))))
        token_surface = ' '.join(str(t.get('surface') or t.get('word') or t.get('text')) for t in selected)
        source_forms = {' '.join(s.casefold().split()) for s in (surface, token_surface)}
        if not isinstance(expected, str) or ' '.join(expected.casefold().split()) not in source_forms:
            raise ValueError('MWE phrase differs from its original source span')
        result[start, end] = dict(start=start, end=end, source='MWE', phrase=surface)
    return [result[k] for k in sorted(result)]


def merge_generation_constraints(set_constraints, mwe_constraints):
    """Merge preselected constraints supplied by callers without a source MWE plan."""
    eligible, _ = partition_mwe_constraints(set_constraints, mwe_constraints)
    return _merge_spans(set_constraints, eligible)


def _merge_spans(set_constraints, mwe_constraints):
    """Merge already compatible spans. Keep SV metadata on identical boundaries."""
    merged = {}
    for row in [*set_constraints, *mwe_constraints]:
        a, b = row['start'], row['end']
        if type(a) is not int or type(b) is not int or not 0 <= a < b:
            raise ValueError('Invalid DA character span')
        if row.get('label_pattern', '.*') != '.*':
            raise ValueError('Current DA constraints specify spans, not POS patterns')
        merged.setdefault((a, b), deepcopy(row))
    spans = sorted(merged)
    for i, (a, b) in enumerate(spans):
        for c, d in spans[i+1:]:
            if a < c < b < d:
                raise ValueError(f'Crossing Set/MWE DA constraints: [{a},{b}) and [{c},{d})')
    return [merged[k] for k in spans]


def verify_mwe_constituents(trees, constraints, token_data):
    """Each multiword span connects to the outside only through its dependency head."""
    from nlp_module.universal_dependency import dependency_portal
    required = set()
    for constraint in constraints:
        ids = [i for i, token in enumerate(token_data)
               if constraint['start'] <= token['start_char'] < token['end_char'] <= constraint['end']]
        if (len(ids) < 2 or token_data[ids[0]]['start_char'] != constraint['start']
                or token_data[ids[-1]]['end_char'] != constraint['end']):
            raise ValueError('MWE boundaries no longer align with parser tokens')
        required.add((ids[0] + 1, ids[-1] + 2))
    if required and not trees:
        raise ValueError('No dependency tree satisfies the MWE constraints')
    for tree in trees if required else ():
        if tree.get('syntax_source') != 'direct_ud':
            raise ValueError('MWE DA requires direct dependency trees')
        heads = [0] * (len(token_data) + 1)
        for governor, dependent in tree['edges']:
            heads[dependent + 1] = governor + 1
        if any(dependency_portal(heads, start, end) is None for start, end in required):
            raise ValueError('MWE is split across multiple external dependency heads')


def align_training_mwes(text, trees, items):
    """Convert only the extracted occurrences to token indices; never search for more."""
    if not items:
        return []
    spans = trees[0]['spans'] if trees else []
    starts = {a: i for i, (a, _) in enumerate(spans)}
    ends = {b: i for i, (_, b) in enumerate(spans)}
    rows = []
    for item in items:
        a, b = item['start'], item['end']
        if (a not in starts or b not in ends or starts[a] >= ends[b]
                or text[a:b] != item['text']):
            raise ValueError(f'MWE [{a}, {b}) does not align with the training tokens')
        rows.append(dict(indices=list(range(starts[a], ends[b]+1)), phrase=item['text'], sources=['llm']))
    return rows


def _effective_selection(source, constraints, spans):
    """Exclude incompatible occurrences before choosing the longest matches."""
    from learning_stage.MWE_detection import select_non_overlapping_mwe_i
    eligible, excluded = constraints, []
    if spans:
        eligible, excluded = partition_mwe_constraints(spans, constraints)
    by_span = {(c['start'], c['end']): c for c in eligible}
    rows = select_non_overlapping_mwe_i(
        [r for r in source if tuple(r['char_span']) in by_span])
    return rows, [by_span[tuple(r['char_span'])] for r in rows], excluded


def validate_constraint_selection(proof):
    scope = proof.get('constraint_scope')
    sets = proof.get('da_df_set_spans')
    if scope not in ('blind', 'training', 'reasoning') or not isinstance(sets, list):
        raise ValueError('Missing MWE DA/DF constraint selection details')
    if scope == 'blind' and sets:
        raise ValueError('Blind MWE constraints cannot use gold Set spans')
    if any(set(s) != {'start', 'end'} for s in sets):
        raise ValueError('MWE exclusion list contains non-span fields')
    # The digest covers both the selection and its inputs. Never arbitrate again
    # at merge time or for each of the five trees.
    active = [(c['start'], c['end']) for c in proof['da_df_constraints']]
    if active != [tuple(r['char_span']) for r in proof['occurrences']]:
        raise ValueError('MWE selections and DA constraints differ')


def vocabulary_from_sources(supplied):
    from learning_stage.MWE_detection import llm_occurrences
    from nlp_module.NLP_stanza_toolkit import normal
    return sorted({normal(r.get('surface_phrase', r.get('lemma', r.get('phrase', r.get('lemma_signature', '')))))
                   for r in llm_occurrences(supplied)})


def freeze_plan(text, trees, forms, supplied=None, *, frozen_vocabulary=False, training_spans=None):
    """Match all token spans and select once for training or MWE-only preparation."""
    source = _mwe_source(text, trees, forms, supplied, frozen_vocabulary=frozen_vocabulary)
    return _select_plan(source, training_spans=training_spans)


def _mwe_source(text, trees, forms, supplied=None, *, frozen_vocabulary):
    """Find all occurrences once, before any Concept group chooses its MWEs."""
    from learning_stage.concept_identification import phrase_matches
    from learning_stage.MWE_detection import llm_occurrences, merge_mwe_sources
    from nlp_module.NLP_stanza_toolkit import syntax_token_records, normal
    forms = sorted(set(map(normal, forms)))
    if any(not v for v in forms):
        raise ValueError('MWE vocabulary contains an empty phrase')
    # None means vocabulary lookup; [] is an explicit sentence with no MWEs.
    candidates = None if supplied is None else list(llm_occurrences(supplied))
    if not trees:
        if forms or supplied:raise ValueError('MWE DA needs original token coordinates')
        candidates = source_occurrences = source_constraints = []
    else:
        if any(t['spans'] != trees[0]['spans'] for t in trees):
            raise ValueError('MWE sources must share original token coordinates')
        if candidates is None:
            candidates = [dict(indices=ids, phrase=surface, sources=['kb'])
                          for ids, surface, _ in phrase_matches(text, trees[0], forms)]
        source_occurrences = merge_mwe_sources(text, trees[0], candidates, source='kb', select_overlap=False)
        source_constraints = build_mwe_generation_constraints(text, source_occurrences, syntax_token_records(text, trees[0]))
    return dict(protocol=PLAN_PROTOCOL, text_sha256=digest(text), vocabulary=forms,
                source_trees_sha256=digest(trees), source_tree_ids=[t['tree_id'] for t in trees],
                source_occurrences=source_occurrences, source_constraints=source_constraints,
                candidates=candidates, discovery='initial_syntax_only', discovery_gold_used=False,
                overlap_policy='longest_first_leftmost', frozen_vocabulary=frozen_vocabulary)


def _select_plan(source, *, training_spans=None, concept_spans=None):
    """Filter against this sentence’s SVs or the current Reasoning group’s Concepts."""
    training = training_spans is not None
    if training and concept_spans is not None:
        raise ValueError('Cannot mix training SVs and blind Concept boundaries')
    scope = 'training' if training else 'reasoning' if concept_spans is not None else 'blind'
    sets = training_spans if training else (concept_spans or [])
    selected, constraints, excluded = _effective_selection(
        source['source_occurrences'], source['source_constraints'], sets)
    plan = dict(source, occurrences=selected, constraints=constraints, gold_used=training,
                constraint_scope=scope, da_df_set_spans=sets,
                da_df_constraints=deepcopy(constraints), da_df_excluded=excluded)
    plan['sha256'] = digest(plan)
    return plan


def validate_plan(text, plan, forms=None):
    if (plan.get('protocol') != PLAN_PROTOCOL or plan.get('text_sha256') != digest(text)
            or plan.get('discovery') != 'initial_syntax_only' or plan.get('discovery_gold_used') is not False
            or plan.get('gold_used') is not (plan.get('constraint_scope') == 'training')
            or plan.get('sha256') != digest({k:v for k,v in plan.items() if k != 'sha256'})
            or (forms is not None and sorted(set(forms)) != plan['vocabulary'])):
        raise ValueError('Changed or stale MWE DA source plan; prepare syntax again')
    if plan.get('frozen_vocabulary'):
        from nlp_module.NLP_stanza_toolkit import normal
        if any(normal(text[c['start']:c['end']]) not in plan['vocabulary']
               for c in plan['source_constraints']):
            raise ValueError('MWE excluded from frozen vocabulary was reintroduced')
    validate_constraint_selection(plan)
    if plan['constraints'] != plan['da_df_constraints']:
        raise ValueError('MWE active constraints differ from the DA plan')
    return plan


def tree_rows(text, tree, forms):
    from rule_set_optimization.remove_hallucination_rules import static_value
    return static_value('mwe_da_tree_validation',(tree,forms),(PLAN_PROTOCOL,text),
                        lambda:_tree_rows(text,tree,forms))


def _tree_rows(text, tree, forms):
    """Validate the sealed MWE view without discovering new forms."""
    proof = tree.get('mwe_da')
    if proof is None:
        # Empty-MWE syntactic fixtures need no parser. Nonempty legacy inputs
        # fail closed, even if their existing trees happen to cover the phrase.
        plan = freeze_plan(text, [tree], forms)
        if plan['occurrences']:
            raise ValueError('Prepare MWE DA/DF before matching; no hidden parser or legacy occurrence DF')
        return []
    if (proof.get('protocol') != PLAN_PROTOCOL or proof.get('text_sha256') != digest(text)
            or proof.get('vocabulary') != sorted(set(forms))
            or proof.get('sha256') != digest({k:v for k,v in proof.items() if k != 'sha256'})
            or proof.get('tree_sha256') != digest({k:v for k,v in tree.items() if k not in ('mwe_da','_sf_mwe_selection')})):
        raise ValueError('MWE DA/DF tree details or vocabulary changed')
    # The sealed rows were selected before DA and verified at seal_syntax.
    return [dict(indices=list(r['indices']), lemma=r['phrase']) for r in proof['occurrences']]


def _lexical_rows(occurrences):
    return [dict(indices=r['indices'], phrase=r['phrase']) for r in occurrences]


def seal_syntax(text, syntax, plan, *, generation, tree_plans=None):
    """Seal one shared plan, or each ranked DT's own plan for crossing Concept groups."""
    from nlp_module.NLP_stanza_toolkit import syntax_token_records, validate_sentence_syntax
    validate_sentence_syntax(text, syntax)
    out = deepcopy(syntax)
    trees = out['trees']
    if trees and any(t['spans'] != trees[0]['spans'] for t in trees):
        raise ValueError('MWE DA candidates must share canonical token coordinates')
    tokens = syntax_token_records(text, trees[0]) if trees else []
    if tree_plans is None:
        plans = {plan['sha256']: plan}
        tree_plans = {t['tree_id']: plan for t in trees}
    else:
        plans = {p['sha256']: p for p in tree_plans.values()}
    for current in plans.values():
        validate_plan(text, current)
        group = [t for t in trees if tree_plans[t['tree_id']]['sha256'] == current['sha256']]
        verify_mwe_constituents(group, current['da_df_constraints'], tokens)
        for r in current['occurrences']:
            a, b = r['indices'][0], r['indices'][-1]
            if not tokens or b >= len(tokens) or [tokens[a]['start_char'], tokens[b]['end_char']] != r['char_span']:
                raise ValueError('DA changed original MWE token boundaries')
    for tree in trees:
        plan = tree_plans[tree['tree_id']]
        rows = deepcopy(_lexical_rows(plan['occurrences']))
        tree.pop('mwe_da', None)
        proof = dict(protocol=PLAN_PROTOCOL, text_sha256=digest(text), vocabulary=plan['vocabulary'],
                     plan_sha256=plan['sha256'], occurrences=rows, tree_sha256=digest(tree))
        proof.update({k:deepcopy(plan[k]) for k in
                      ('constraint_scope','da_df_set_spans','da_df_constraints','da_df_excluded',
                       'source_constraints','source_occurrences')})
        proof['sha256'] = digest(proof)
        tree['mwe_da'] = proof
    if len(plans) == 1:
        metadata = dict(plan=deepcopy(next(iter(plans.values()))))
        identity = next(iter(plans))
    else:
        metadata = dict(plans=deepcopy(plans))
        identity = [tree_plans[t['tree_id']]['sha256'] for t in trees]
    out['diagnostics'] = dict(out['diagnostics'], returned_trees=len(trees),
        mwe_da_df=dict(protocol=PLAN_PROTOCOL, generation=deepcopy(generation),
                       df_applied=False, verified_tree_count=len(trees), **metadata))
    out['backend_sha256'] = digest([syntax['backend_sha256'], PLAN_PROTOCOL, identity])
    validate_sentence_syntax(text, out)
    return out


def prepare_blind_syntax(text, syntax, forms, *, parser=None):
    """Explicit preparation boundary, shared by all Reasoning entry points."""
    from nlp_module.NLP_stanza_toolkit import validate_sentence_syntax
    validate_sentence_syntax(text, syntax)
    if (syntax['diagnostics'].get('gold_annotations_used') is not False or
            syntax['diagnostics'].get('training_filters_applied') is not False):
        raise ValueError('Blind MWE preparation cannot reuse gold-filtered training syntax')
    previous = syntax['diagnostics'].get('mwe_da_df')
    if previous is not None:
        plan = validate_plan(text, previous['plan'], forms)
        if plan['constraint_scope'] != 'blind':
            raise ValueError('Blind MWE preparation cannot reuse training Set exclusions')
        for tree in syntax['trees']:
            tree_rows(text, tree, forms)
            if tree['mwe_da']['plan_sha256'] != plan['sha256']:
                raise ValueError('Mixed MWE DA plans in one sentence')
        return syntax
    plan = freeze_plan(text, syntax['trees'], forms, frozen_vocabulary=True)
    if plan['constraints']:
        if parser is None or not callable(getattr(parser,'parse_constrained',None)):
            raise ValueError('MWE DA requires an explicit constrained parser or sealed MWE syntax')
        generated = parser.parse_constrained(text, plan['constraints'])
        if (generated['diagnostics'].get('gold_annotations_used') is not False or
                generated['diagnostics'].get('training_filters_applied') is not False):
            raise ValueError('Blind MWE DA cannot consume training/gold-constrained syntax')
        generation = generated['diagnostics'].get('mwe_constraint_generation', {})
        if (generation.get('constraints') != plan['constraints'] or
                generation.get('parser_constraint_info',{}).get('fallback_used') is not False):
            raise ValueError('Parser did not apply the frozen blind MWE constraints')
    else:
        generated = syntax
        generation = dict(constraints=[], parser_called=False)
    return seal_syntax(text, generated, plan, generation=generation)


def model_vocabulary(model):
    """Return the union of the training MWEs for blind Reasoning."""
    recognition = model['resources']['recognition']
    branches = list(recognition.values()) if 'mwes' not in recognition else [recognition]
    from learning_stage.MWE_detection import SENTENCE_PROTOCOL
    if any(b.get('mwe_sentence_protocol') not in (None,SENTENCE_PROTOCOL) for b in branches):
        raise ValueError('Old model MWE policy must be rebuilt, not relabelled')
    if any(b.get('mwes') and b.get('mwe_sentence_protocol')!=SENTENCE_PROTOCOL for b in branches):
        raise ValueError('Model MWE vocabulary lacks the current DA/DF contract')
    values = [b['mwes'] for b in branches]
    if not values or any(v != values[0] for v in values):
        raise ValueError('MC/Reasoning channels must share the same MWE vocabulary')
    return values[0]
