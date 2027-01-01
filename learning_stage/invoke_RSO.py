"""(5) Delegate Learning's rule-set optimisation to RSO."""
from rule_set_optimization import RSO_entry


POLICY = RSO_entry.POLICY


def ruleset_optimisation(payload, candidates, syntax, ner_by_index, *, identity,
                         annotated, blind_syntax_by_index, parser_config, workers, progress):
    return RSO_entry.ruleset_optimisation(
        payload, candidates, syntax, ner_by_index, identity=identity,
        annotated=annotated, blind_syntax_by_index=blind_syntax_by_index, parser_config=parser_config,
        workers=workers, progress=progress,
    )
