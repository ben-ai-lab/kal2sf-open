"""Ruleset Optimisation: match, remove conflicting rules, then verify Loss."""
from pathlib import Path
import tempfile

from .remove_hallucination_rules import (
    JointReferences, make_pack, remove_conflicts, training_matches, verify_model,
)
from .loss_calculation import STRICT_SPAN_POLICY
from .generate_VRS import prepare_s_inputs


POLICY = 'whole-rule-all-candidate-error-closure-no-long-bio-v5'


def ruleset_optimisation(payload, candidates, syntax, ner_by_index, *, identity,
                         annotated, blind_syntax_by_index, parser_config, workers, progress):
    """Use one index for candidate hits; recheck winners with the inference matcher."""
    rows = payload['training_rows']
    rules = candidates['rules']
    refs = JointReferences(payload['observations'], rows)

    with tempfile.TemporaryDirectory(prefix='kal2-cover-blind-') as temp:
        directory = Path(temp)
        ct_cache = str(directory / 'blind_ct')
        paths = prepare_s_inputs(
            rows, syntax, payload['provenance'].get('mwe_inventory') or [], blind_syntax_by_index,
            directory, parser_config, annotated=annotated,
        )

        root = dict(schema=payload['schema'], recognition=candidates['recognition'],
                    boundary_task=payload['task'])
        gold = set()
        for index, labels in refs.gold.items():
            gold.update((index, *label) for label in labels)
        records = training_matches(rows, gold, rules, root, paths, ner_by_index, workers, progress,
                                   ct_cache, directory / 'root.sqlite')
        ids, expected, traces = remove_conflicts(records, progress=progress)
        final = make_pack(candidates, payload['schema'], ids, identity, task=payload['task'])
        if annotated:
            final.update(terminal_span_scoring=STRICT_SPAN_POLICY, reasoning_concept_da=True)
        state = verify_model(final, refs, rows, paths, ner_by_index, workers,
                             progress, ct_cache, expected, annotated=annotated)
    return final, ids, state, traces, len(gold)
