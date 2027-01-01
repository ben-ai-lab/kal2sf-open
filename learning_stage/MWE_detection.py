"""Use sentence-specific training MWEs and publish their union for Reasoning."""
from __future__ import annotations
from typing import Any, Mapping, Sequence


def training_occurrences(rows, records):
    """Index only the selected training rows. An empty result is not a missing result."""
    by_index, unavailable = {}, []
    for row in rows:
        i, text = row['dataset_index'], row['text']
        key = str(i)
        if not isinstance(records, dict) or key not in records:
            raise ValueError(f'Missing sentence-level MWE result for training #{i}')
        items = records[key]
        if items is None:
            unavailable.append(i)
            by_index[i] = []
            continue
        if not isinstance(items, list):
            raise ValueError(f'Missing sentence-level MWE result for training #{i}')
        by_index[i] = []
        for item in items:
            a, b = item['start'], item['end']
            if (type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text)
                    or ('text' in item and text[a:b] != item['text']) or len(text[a:b].split()) < 2):
                raise ValueError(f'MWE does not match training #{i}')
            by_index[i].append(dict(start=a, end=b, text=text[a:b]))
    if unavailable:
        import warnings
        warnings.warn(f'No usable MWE response for training indices {unavailable}; '
                      'no MWE constraints applied to those rows.', RuntimeWarning)
    return by_index


def select_non_overlapping_mwe_i(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Longest token span first. Ties go left; only selected spans block others."""
    candidates = []
    for row in rows:
        ids = sorted(set(map(int, row.get('indices', ()))))
        if len(ids) < 2:
            continue
        if ids[-1] - ids[0] + 1 != len(ids):
            raise ValueError('MWE requires a contiguous token span')
        candidates.append(dict(row, indices=ids))

    occupied, selected = set(), []
    for row in sorted(candidates, key=lambda r: (
            -len(r['indices']), r['indices'][0], r.get('phrase', ''), r.get('depth', 0))):
        if occupied.isdisjoint(row['indices']):
            selected.append(row)
            occupied.update(row['indices'])
    return sorted(selected, key=lambda r: r['indices'][0])


PROTOCOL = 'sf-whole-mwe-cover-v1'
EXTRACTION_PROTOCOL = 'llm-only-v4'
# A published lexicon remains valid; only discovery and new DA plans changed.
SENTENCE_PROTOCOL = 'corpus-mwe-longest-first-R-S-v8'


def llm_occurrences(rows):
    """A supplied discovery row defaults to LLM. Never re-label a fixed-only receipt."""
    for row in rows:
        sources = row.get('sources', [row.get('origin', 'llm')])
        if 'llm' not in sources:
            continue
        clean = {k: v for k, v in row.items()
                 if k not in {'fixed_inputs', 'supporting_tree_ids', 'origin'}}
        yield dict(clean, sources=['llm'])


def sentence_mwe_selection(text, trees, forms):
    """Read the same frozen post-DA/DF MWE views for R, S and Reasoning.

    Matching never discovers new forms from the parser. Validation is statically cached.
    """
    from nlp_module.BIO_tagging_DA import tree_rows
    return {t['tree_id']:tree_rows(text,t,forms) for t in trees}


def canonical_training_mwes(rows, syntax, supplied):
    """Keep each training selection local. Only Reasoning gets the union."""
    from nlp_module.BIO_tagging_DA import validate_plan
    if not rows:
        return [], {}
    if 'mwe_da_df' in syntax[rows[0]['dataset_index']].get('diagnostics', {}):
        inventory, selected = set(), {}
        for row in rows:
            i, text = row['dataset_index'], row['text']
            saved = syntax[i]
            plan = validate_plan(text, saved['diagnostics']['mwe_da_df']['plan'])
            if plan['constraint_scope'] != 'training':
                raise ValueError(f'Expected training MWE plan for #{i}')
            inventory.update(plan['vocabulary'])
            selected[i] = sentence_mwe_selection(text, saved['trees'], plan['vocabulary'])
        return sorted(inventory), selected
    forms = set()
    for row in rows:
        idx = row['dataset_index']
        for tree in syntax[idx]['trees']:
            occurrences = supplied.get(idx, {}).get(tree['tree_id'], [])
            merged = merge_mwe_sources(row['text'], tree, occurrences, source='llm', select_overlap=False)
            forms.update(m['phrase'] for m in merged)
    inventory = sorted(forms)
    selected = {}
    for row in rows:
        idx = row['dataset_index']
        selected[idx] = sentence_mwe_selection(row['text'], syntax[idx]['trees'], inventory)
    return inventory, selected


def bind_sentence_mwes(text, trees, resources):
    """Use sentence-local MWE constraints in training and the frozen union in Reasoning."""
    recognition = resources['recognition']
    protocol = recognition.get('mwe_sentence_protocol')
    if protocol is None:
        return trees
    if protocol != SENTENCE_PROTOCOL:
        raise ValueError('Stale MWE matching protocol; rebuild Learning and syntax')
    from rule_set_optimization.remove_hallucination_rules import static_value, frozen_digest
    forms = recognition['mwes']
    fingerprint = frozen_digest(forms)
    proof = trees[0].get('mwe_da', {}) if trees else {}
    if proof.get('constraint_scope') == 'training':
        if not set(proof['vocabulary']).issubset(forms):
            raise ValueError('Training MWEs outside the model inventory')
        forms = proof['vocabulary']
    selected = static_value('sentence_mwe_selection', (trees, forms), (SENTENCE_PROTOCOL, text),
                            lambda: sentence_mwe_selection(text, trees, forms))
    bound = []
    for tree in trees:
        selection = dict(protocol=SENTENCE_PROTOCOL, text=text, vocabulary_sha256=fingerprint,
                         rows=selected[tree['tree_id']])
        bound.append(dict(tree, _sf_mwe_selection=selection))
    return bound


def merge_mwe_sources(text, tree, rows, *, source, select_overlap=True):
    """Deduplicate complete LLM occurrences and their frozen vocabulary matches."""
    from nlp_module.NLP_stanza_toolkit import normal
    merged = {}
    for raw in llm_occurrences(rows) if source == 'llm' else rows:
        ids = raw.get('indices')
        if (not isinstance(ids, list) or len(ids) < 2 or
                any(type(i) is not int or not 0 <= i < len(tree['spans']) for i in ids)
                or ids != list(range(ids[0], ids[-1]+1))):
            raise ValueError('MWE union requires exact contiguous token spans')
        lo, hi = tree['spans'][ids[0]][0], tree['spans'][ids[-1]][1]
        phrase = normal(text[lo:hi])
        supplied = raw.get('lemma', raw.get('lemma_signature', raw.get('phrase', '')))
        if normal(supplied) != phrase:
            raise ValueError('MWE union surface differs from its actual source span')
        previous = merged.get(tuple(ids))
        value = dict(raw, indices=list(ids), phrase=phrase, lemma_signature=phrase,
                     surface_phrase=text[lo:hi], char_span=[lo, hi])
        value.setdefault('sources', [source])
        if previous is not None:
            value = dict(previous, sources=sorted(set(previous['sources']) | set(value['sources'])))
        merged[tuple(ids)] = value
    values = list(merged.values())
    return select_non_overlapping_mwe_i(values) if select_overlap else values


def selected_mwes(rows):
    """Reuse the existing MWE-I non-overlap policy, never split a chosen span."""
    normalized = []
    for row in rows:
        ids = row.get('indices', [])
        value = row.get('lemma', row.get('lemma_signature', row.get('phrase', '')))
        if (not isinstance(ids, list) or len(ids) < 2 or ids != sorted(set(ids))
                or any(type(i) is not int or i < 0 for i in ids)
                or ids != list(range(ids[0], ids[-1] + 1))
                or not isinstance(value, str) or not value.strip()):
            raise ValueError('Whole MWE requires a complete contiguous source span')
        normalized.append(dict(row, indices=ids, phrase=value))
    return [dict(indices=row['indices'], lemma=row['phrase'])
            for row in select_non_overlapping_mwe_i(normalized)]
