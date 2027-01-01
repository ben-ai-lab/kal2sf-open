"""Validate Rule Set Generation: prepare training inputs and emit S, without rule IDs or labels."""
from contextlib import ExitStack, closing, contextmanager


def prepare_s_inputs(rows, syntax, forms, supplied, folder, parser_config, *, annotated):
    """Freeze one syntax input per training sentence for both passes over S."""
    from nlp_module.NLP_entry import IndexedSentenceData, _pack_syntax

    if annotated and isinstance(syntax, IndexedSentenceData):
        # DD already sealed these trees. Share their locations, not another copy.
        return syntax.entries

    if annotated:
        inputs = ((row['dataset_index'], syntax[row['dataset_index']]) for row in rows)
    else:
        inputs = _blind_inputs(rows, syntax, forms, supplied, parser_config)

    paths = {}
    with closing(inputs):
        for index, source in inputs:
            path = folder / f'{index}.zlib'
            path.write_bytes(_pack_syntax(source))
            paths[index] = path
    return paths


def _blind_inputs(rows, syntax, forms, supplied, parser_config):
    """Parse only when training filters or missing MWE constraints require it."""
    from nlp_module.NLP_entry import live_parser, _unpack_syntax
    from nlp_module.NLP_stanza_toolkit import DEFAULT_CORENLP_HOME, backend_identity
    from nlp_module.BIO_tagging_DA import prepare_blind_syntax

    identity = backend_identity()
    sources = syntax if supplied is None else supplied
    parser = None
    with ExitStack() as stack:
        for row in rows:
            index, text = row['dataset_index'], row['text']
            source = sources[index]
            if isinstance(source, (bytes, bytearray)):
                source = _unpack_syntax(source)
            meta = source['diagnostics']
            if meta.get('parser_identity') != identity:
                raise ValueError('Wrong CT backend in Learning; regenerate syntax and Concept caches')
            filtered = meta.get('gold_annotations_used') is not False or meta.get('training_filters_applied') is not False
            if filtered and supplied is not None:
                raise ValueError('Gold-filtered syntax supplied for blind S')

            needs_mwe = forms and meta.get('mwe_da_df') is None
            if parser is None and (filtered or needs_mwe):
                config = parser_config or dict(classpath=str(DEFAULT_CORENLP_HOME / '*'))
                parser = stack.enter_context(live_parser(config))
            if filtered:
                source = parser.parse(text)
            yield index, prepare_blind_syntax(text, source, forms, parser=parser)


@contextmanager
def sentence_inputs(job, schema):
    """Keep the training NE view scoped to one request."""
    from nlp_module.NLP_entry import IndexedSentenceData, _unpack_syntax
    from nlp_module.named_entity_recognition import (
        TRAINING_MC_VIEW, blind_annotation, training_mc_ne_scope,
    )

    index, text, entry, ne = job
    with ExitStack() as stack:
        if isinstance(ne, dict) and ne.get('protocol') == TRAINING_MC_VIEW:
            stack.enter_context(training_mc_ne_scope())
        if isinstance(entry, tuple):
            syntax = IndexedSentenceData({index: entry})[index]
        else:
            syntax = _unpack_syntax(entry.read_bytes())
        yield index, text, syntax, blind_annotation(ne, schema=schema, reasoning=False)


def generate_s(graph, patterns):
    """Collect each (query, BIO) once. A single tree must match the entire pattern."""
    spans = set()
    for tree in graph.graphs:
        tree.query_index(patterns, spans=spans)
    return spans
