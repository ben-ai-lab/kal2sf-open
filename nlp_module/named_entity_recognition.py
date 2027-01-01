"""Whole-sentence NER entry points and shared entity-span helpers."""

from collections import defaultdict, OrderedDict
from copy import deepcopy
from pathlib import Path
from threading import RLock
from weakref import WeakValueDictionary
import gzip
import json
import math
import os

from filelock import FileLock

from nlp_module import NLP_settings as paths
from knowledge_base.Services_read import digest
from rule_set_optimization.remove_hallucination_rules import static_value
from nlp_module.NLP_settings import NER_MODEL as MODEL
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from nlp_module.NLP_stanza_toolkit import (
    STANZA_INIT_LOCK, STANZA_VERSION, ner_text, require_stanza, strip_terminal_punctuation,
)
from learning_stage import learning_settings as learning
from reasoning_stage import reasoning_settings as reasoning_config
import atexit


PRESERVE_ARTICLE_POLICY = 'preserve-native-boundaries-including-articles-v1'


SNIPS_K2_MIN_PERCENT = 15


def raw_protocol(k):
    return f'stanza-ontonotes-electra-large-crf-r{k}-s{k}-keep-articles-no-da-v3'


def roc_policy(k):
    return f'task-roc-k{k}-all-pf{SNIPS_K2_MIN_PERCENT}-exact-constituent-then-longer-per-tree-v5'


SNIPS_RAW = raw_protocol(learning.NER_TOP_K)
_RAW_LIMITS = {learning.NER_TOP_K, reasoning_config.NER_TOP_K}
RAW_PROTOCOLS = {raw_protocol(k) for k in _RAW_LIMITS}
SNIPS_POLICY = roc_policy(learning.NER_TOP_K)
SNIPS_VIEW = f'snips-sentence-roc-k{learning.NER_TOP_K}-pf{SNIPS_K2_MIN_PERCENT}-first-type-per-bio-v6'
SNIPS_REASONING_VIEW = 'snips-sentence-roc-score-threshold'
SNIPS_REASONING_POLICY = 'task-roc-score-threshold'
SNIPS_VIEWS = {SNIPS_VIEW: SNIPS_POLICY + '-first-type-per-bio', SNIPS_REASONING_VIEW: SNIPS_REASONING_POLICY}
TRAINING_MC_VIEW = 'snips-training-local-bio-da-native-outside-v2'
_mc_scope = ContextVar('training_mc_ne', default=False)


@contextmanager
def training_mc_ne_scope():
    token = _mc_scope.set(True)
    try:
        yield
    finally:
        _mc_scope.reset(token)


def require_training_mc():
    if not _mc_scope.get():
        raise ValueError('A compact training replay is private to MC; Reasoning starts from native NER')


def constrained_span_top1(scores, transitions, vocabulary, segments, *, labelled=()):
    """Only constrain annotated blocks. Free tokens retain native CRF transitions."""
    import numpy as np
    tags = {v:i for i,v in enumerate(vocabulary)}
    free = [(None, [i]) for i in range(len(vocabulary))]
    outside_ne = [(None, [tags['O']])]
    def gap(i):
        # Annotated tokens without an eligible NE are not an unlabelled gap.
        return i, outside_ne if i in labelled else free

    blocks = []
    pos = 0
    for start,end,choices in segments:
        if not pos <= start < end <= len(scores):
            raise ValueError('Flat MC NE requires ordered disjoint token spans')
        blocks.extend(gap(i) for i in range(pos, start))
        variants=[]
        for t in choices:
            seq=(['S-'] if end==start+1 else ['B-']+['I-']*(end-start-2)+['E-'])
            variants.append((t,[tags[p+t] for p in seq]))
        blocks.append((start,variants))
        pos=end
    blocks.extend(gap(i) for i in range(pos, len(scores)))
    prev=last=None
    history=[]
    for start,variants in blocks:
        ids=np.asarray([seq for _,seq in variants])
        first=ids[:,0]
        if prev is None:
            parent=None
            best=scores[start,first].copy()
        else:
            choices=prev[:,None]+transitions[last[:,None],first]
            parent=choices.argmax(axis=0)
            best=choices[parent,np.arange(len(first))]+scores[start,first]
        for k in range(1,ids.shape[1]):
            best=best+transitions[ids[:,k-1],ids[:,k]]+scores[start+k,ids[:,k]]
        history.append((variants,parent))
        prev,last=best,ids[:,-1]
    winner=int(prev.argmax())
    result=[]
    for variants,parent in reversed(history):
        if variants[winner][0] is not None:
            result.append(variants[winner][0])
        if parent is not None:
            winner=int(parent[winner])
    return result[::-1]


def _training_bios(row):
    # Include MAX/EXT-only slots, but never tell the word-list matcher their labels.
    return tuple((e['start'], e['end']) for e in row['entities'])


def outside_training_bios(start, end, bios):
    return all(end <= a or start >= b for a, b in bios)


def select_training_ne(row, raw, schema, decoder, cache=None):
    """DA on the original labelled sentence; score-filter native paths only outside labels."""
    text = ner_text(row)
    if (raw.get('protocol') != SNIPS_RAW or raw['text'] != text or
            raw.get('gold_labels_used') is not False or raw.get('private_da_used') is not False):
        raise ValueError('Expected native, label-blind sentence NER')
    tokens = raw['tokens']
    entities = row.get('source_entities', row['entities'])
    bios = tuple((e['start'], e['end']) for e in entities)
    limit = len(row['text'])
    starts = {t['start']: j for j,t in enumerate(tokens)}
    ends = {t['end']: j+1 for j,t in enumerate(tokens)}
    roc = schema_roc(schema)
    vocab = raw['provider']['tag_vocabulary']
    segments, offsets, missed = [], [], []
    for e in sorted(entities, key=lambda e:e['start']):
        lo, hi, label = e['start'], e['end'], e['entity']
        types = set(roc).intersection(schema[label].get('ner_values', ()))
        if not types:
            continue
        a, b = starts.get(lo), ends.get(hi)
        if a is None or b is None or a >= b:
            missed.append((lo, hi, label, 'token_alignment'))
            continue
        length = b - a
        if length == 1:
            prefixes = ('S-',)
        elif length == 2:
            prefixes = ('B-', 'E-')
        else:
            prefixes = ('B-', 'I-', 'E-')
        choices = sorted(t for t in types if all(p+t in vocab for p in prefixes))
        if not choices:
            missed.append((lo, hi, label, 'no_legal_type'))
            continue
        segments.append((a,b,choices))
        offsets.append(f'{lo}:{min(hi, limit)}')

    def decode():
        with decoder._lock:
            decoder._start()
            if decoder.identity != raw['provider']:
                raise ValueError('DA and cached NER models differ')
            with decoder._engine.lock:
                actual, scores, transitions = decoder._emissions(text)
        if actual != tokens:
            raise ValueError('DA tokenizer differs from cached NER tokens')
        labelled = {i for i, t in enumerate(tokens)
                    if not outside_training_bios(t['start'], t['end'], bios)}
        return constrained_span_top1(scores, transitions, vocab, segments, labelled=labelled)

    ambiguous = any(len(types)>1 for _,_,types in segments)
    if not ambiguous:
        winners = [types[0] for _,_,types in segments]
    elif cache is None:
        winners = decode()
    else:
        winners = cache.get([text, tokens, bios, segments], decode)
    # Only native entities wholly outside the labelled BIOs use the S score threshold.
    # The DA winners above do not need a witness in this prefix.
    top_k = path_limit(raw, learning)
    spans = _training_bios(row)
    types = span_index(e for e in sentence_entities(raw['native_unique_entities'], text)
                       if e['type'] in roc and outside_training_bios(e['start'], e['end'], spans)
                       and min(e['candidate_ranks']) <= top_k)
    types.update({key: [t] for key, t in zip(offsets, winners, strict=True)})
    return dict(protocol=TRAINING_MC_VIEW, text=row['text'], provider=raw['provider'],
                span_types=types, task=row['intent'], task_roc=roc, training_bios=spans,
                unavailable=missed, ambiguous=ambiguous,
                gold_labels_used=True, private_da_used=True)


def accepted_training_spans(view):
    require_training_mc()
    return view['span_types']


def _binding(row):
    from knowledge_base.Services_read import digest
    return digest([ner_text(row), row.get('source_entities', row['entities'])])


def seal_training_ne(rows, views, task):
    first = views[rows[0]['dataset_index']]
    sentences, missed = {}, []
    aligned = native = 0
    for row in rows:
        i = row['dataset_index']
        v = views[i]
        if (v['text'] != row['text'] or v['provider'] != first['provider'] or v['protocol'] != TRAINING_MC_VIEW
                or v['task'] != task or tuple(v['task_roc']) != tuple(first['task_roc'])
                or not v['gold_labels_used'] or not v['private_da_used']):
            raise ValueError('Wrong constrained training NE details')
        sentences[str(i)] = [_binding(row), v['span_types']]
        count = sum(f'{a}:{b}' in v['span_types'] for a, b in _training_bios(row))
        aligned += count
        native += len(v['span_types']) - count
        missed.extend((i,*item) for item in v['unavailable'])
    return dict(provider=first['provider'], sentences=sentences, audit=dict(
        policy=TRAINING_MC_VIEW, task=task, task_roc=first['task_roc'], sentences=len(rows),
        aligned=aligned, native_outside=native, native_outside_top_k=learning.NER_TOP_K,
        ner_score_diff_threshold=learning.NER_SCORE_DIFF_THRESHOLD, unavailable=missed,
        ambiguous_sentences_decoded=sum(v['ambiguous'] for v in views.values()),
        gold_labels_used=True, private_da_used=True))


def prepared_training_ne(rows, details, schema=None):
    audit = (details or {}).get('audit', {})
    if (audit.get('policy') != TRAINING_MC_VIEW
            or audit.get('native_outside_top_k') != learning.NER_TOP_K
            or audit.get('ner_score_diff_threshold') != learning.NER_SCORE_DIFF_THRESHOLD
            or (schema is not None and tuple(audit.get('task_roc', ())) != schema_roc(schema))
            or audit.get('gold_labels_used') is not True or audit.get('private_da_used') is not True):
        raise ValueError('Rebuild Task preparation: S requires training NE DA')
    views = {}
    for row in rows:
        i = row['dataset_index']
        binding, types = details['sentences'][str(i)]
        if binding != _binding(row) or row['intent'] != audit['task']:
            raise ValueError('DA result belongs to a different training sentence')
        views[i] = dict(protocol=TRAINING_MC_VIEW, text=row['text'], provider=details['provider'],
            task=audit['task'], task_roc=audit['task_roc'], span_types=types,
            training_bios=_training_bios(row),
            gold_labels_used=True, private_da_used=True)
    return views, audit


def _accepted_ne(view, report):
    active = report.get('active_centres', {})
    spans = (view.get('blind_role_vote') or report).get('matching_ne_spans', view['span_types'])
    for bio in spans if view.get('defer_boundary_filter') else report['winners']:
        types = [t for t in spans.get(bio, ()) if bio not in active or 'NE:'+t in active[bio]]
        if types:
            yield bio, types


def schema_roc(schema):
    # Every projection of a sealed Task schema carries the full ROC, even if
    # a phase currently has no active provider of a particular type.
    row = next(iter((schema or {}).values()), {})
    types = row.get('sentence_roc_types')
    return None if types is None else tuple(types)


def _eligible_roc_pairs(pairs, count, roc, view):
    if roc is None:
        raise ValueError('Task ROC is required before selecting SNIPS BIO spans')
    allowed = frozenset(roc)
    min_votes = 1 if view == SNIPS_REASONING_VIEW else max(1, (count * SNIPS_K2_MIN_PERCENT + 99) // 100)
    return (e for e in pairs if e['type'] in allowed and len(e['candidate_ranks']) >= min_votes)


def first_at_bio(pairs, *, collisions_only=False):
    """Exact offsets only. Native ranks are in descending whole-path score order."""
    best, competing = {}, set()
    for e in pairs:
        bio = (e['start'], e['end'])
        old = best.get(bio)
        if old is not None and old['type'] != e['type'] and collisions_only:
            competing.add(bio)
        if old is None or e['candidate_ranks'][0] < old['candidate_ranks'][0]:
            best[bio] = e
    return {bio:best[bio] for bio in competing} if collisions_only else best


def path_limit(annotation, settings):
    """Keep paths within the stage's rank limit and score difference from rank one."""
    candidates = annotation.get('candidates')
    if candidates is None:
        return settings.NER_TOP_K
    scores = [c['native_score'] for c in candidates[:settings.NER_TOP_K]]
    return prefix_length(scores, settings.NER_SCORE_DIFF_THRESHOLD)


def sentence_entities(pairs, text):
    """Map native entities to syntax coordinates without changing the cached Stanza output."""
    limit = len(strip_terminal_punctuation(text))
    if limit == len(text):
        return pairs
    projected = {}
    for e in pairs:
        a, b = e['start'], min(e['end'], limit)
        if a >= b:
            continue
        key = a, b, e['type']
        if key in projected:
            ranks = set(projected[key]['candidate_ranks']).union(e['candidate_ranks'])
            projected[key] = dict(projected[key], candidate_ranks=sorted(ranks))
        else:
            projected[key] = e if b == e['end'] else dict(e, end=b, text=text[a:b])
    return list(projected.values())


def ranked_entities(pairs, top_k):
    """Restrict both entities and their group membership to the retained paths."""
    kept = []
    for entity in pairs:
        ranks = [rank for rank in entity['candidate_ranks'] if rank <= top_k]
        if ranks:
            kept.append(dict(entity, candidate_ranks=ranks))
    return kept


def select_roc_entities(pairs, count, roc, *, view=SNIPS_VIEW, top_k=None):
    """Keep eligible entities per NER group, or the first eligible type per BIO."""
    if top_k is not None and top_k < count:
        if view != SNIPS_REASONING_VIEW or top_k < 1:
            raise ValueError('A truncated beam requires a positive blind Reasoning limit')
        pairs = ranked_entities(pairs, top_k)
        count = top_k
    eligible = _eligible_roc_pairs(pairs, count, roc, view)
    if view == SNIPS_REASONING_VIEW:
        return list(eligible)
    best = first_at_bio(eligible)
    return [best[bio] for bio in sorted(best)]


def _roc_view(annotation, roc, view, top_k=None):
    from knowledge_base.Services_read import digest
    from learning_stage.concept_identification import validate_ner_annotation
    if roc is None:
        raise ValueError('Raw SNIPS K1 cannot enter S without its frozen Task ROC')
    key = tuple(sorted(set(roc)))
    def project():
        validate_ner_annotation(annotation['text'], annotation)
        # Parser votes belong to one blind syntax pool, not to raw NER or MC.
        source = {k:v for k,v in annotation.items() if k != 'blind_role_vote'}
        pairs = sentence_entities(annotation['native_unique_entities'], annotation['text'])
        kept = select_roc_entities(pairs, annotation['candidate_count'], key,
                                   view=view, top_k=top_k)
        spans = span_index(kept)
        identity = dict(annotation['provider'], protocol=view, containment=SNIPS_VIEWS[view], task_roc=list(key))
        identity.pop('blind_top_k', None)
        if top_k is not None and top_k != identity['candidate_limit']:
            identity['blind_top_k'] = top_k
        return dict(source, protocol=view, provider=identity, entities=kept, unique_entities=kept,
                    r_entities=kept, span_types=spans, r_span_types=spans, containment_removed=[],
                    source_sha256=digest([annotation['text'], annotation['tokens'], annotation['candidates'], identity]))
    return static_value(view, (annotation,), (key, top_k), project)


def span_index(entities):
    result = defaultdict(set)
    for e in entities:
        result[f"{e['start']}:{e['end']}"].add(e['type'])
    return {k: sorted(v) for k, v in result.items()}


def maximal_entities(entities):
    """Exact dedup then same-type containment sweep, O(E log E); never fuse."""
    grouped = defaultdict(list)
    unique = {(e['start'], e['end'], e['type']): e for e in entities}
    for e in unique.values():
        grouped[e['type']].append(e)
    kept, removed = [], []
    for rows in grouped.values():
        largest = None
        for e in sorted(rows, key=lambda e: (e['start'], -e['end'])):
            if largest is not None and e['end'] <= largest['end']:
                removed.append(dict(entity=e, covered_by=[largest['start'], largest['end'], largest['type']]))
            else:
                kept.append(e)
                largest = e
    return sorted(kept, key=lambda e: (e['start'], e['end'], e['type'])), removed


def reasoning_identity(provider):
    """Use the training model and tag vocabulary with the Reasoning path count."""
    if not provider:
        return provider
    fields = ('library', 'library_version', 'model', 'decoder', 'tag_vocabulary',
              'containment', 'article_policy', 'tokenize_no_ssplit', 'predict_tagset')
    identity = {key: provider[key] for key in fields if key in provider}
    return dict(identity, candidate_limit=reasoning_config.NER_TOP_K,
                protocol=raw_protocol(reasoning_config.NER_TOP_K))


def reasoning_decoder_for(schema):
    return ReasoningRankedNER if schema_roc(schema) is not None else ReasoningSentenceNER


@lru_cache(maxsize=2)
def default_reasoning_ner(snips=False, *, decoder=None):
    if decoder is None:
        decoder = ReasoningRankedNER if snips else ReasoningSentenceNER
    provider = decoder(memory_entries=1)
    atexit.register(provider.close)
    return provider


def reasoning_provider_for(schema):
    return default_reasoning_ner(decoder=reasoning_decoder_for(schema))


def blind_annotation(annotation, *, schema=None, roc=None, reasoning=None):
    """Project K1 at the entry point; shared tree matchers preserve that projection.

    Raw SNIPS defaults to the legacy PF view. An explicit change of stage reselects
    from all native candidates, never just the previous stage's survivors.
    Non-SNIPS inputs and parent fragments retain their existing policy.
    """
    if not isinstance(annotation, dict):
        return annotation
    if 'training_da' in annotation:
        annotation = {k: v for k, v in annotation.items() if k != 'training_da'}
    protocol = annotation.get('protocol')
    if protocol == TRAINING_MC_VIEW:
        if reasoning:
            raise ValueError('Blind Reasoning cannot consume training MC NE')
        require_training_mc()
        return annotation
    if protocol in RAW_PROTOCOLS or protocol in SNIPS_VIEWS:
        expected = schema_roc(schema) if schema is not None else roc
        view = SNIPS_REASONING_VIEW if reasoning else SNIPS_VIEW
        top_k = path_limit(annotation, reasoning_config) if reasoning else None
        if protocol in RAW_PROTOCOLS:
            return _roc_view(annotation, expected, view, top_k)
        if (schema is not None and expected is None or expected is not None and
                tuple(sorted(set(expected))) != tuple(annotation['provider']['task_roc'])):
            raise ValueError('Sentence NE was filtered under a different Task ROC')
        if ((reasoning is not None and protocol != view) or
                (top_k is not None and annotation['provider'].get('blind_top_k', annotation['candidate_limit']) != top_k)):
            return _roc_view(annotation, annotation['provider']['task_roc'], view, top_k)
        return annotation
    if str(annotation.get('protocol', '')).startswith('snips-sentence-roc-'):
        raise ValueError(f'Stale sentence ROC view; reselect from raw K1={learning.NER_TOP_K}')
    if schema_roc(schema) is not None or roc is not None:
        raise ValueError(f'SNIPS Task ROC requires fresh K1={learning.NER_TOP_K} native data, not an older sentence view')
    if 'protocol' not in annotation:  # explicit non-model test/legacy fixture
        return annotation
    if annotation.get('protocol') == PROTOCOL:
        def project():
            from learning_stage.concept_identification import validate_ner_annotation
            text = annotation['text']
            validate_ner_annotation(text, annotation)
            if annotation['candidate_limit'] != ReasoningSentenceNER.limit:
                # Legacy training caches may genuinely have only 20 paths.
                # Never call those 100 votes or extrapolate missing ranks.
                out = default_reasoning_ner()(text)
                ReasoningSentenceNER.validate_annotation(text, out)
                if ReasoningSentenceNER.training_identity(out['provider']) != annotation['provider']:
                    raise ValueError('Sentence S decoder differs from the frozen training checkpoint')
                return out
            from knowledge_base.Services_read import digest
            # Use exactly the online decoder's selector; share immutable BIO
            # paths and tokens instead of deep-copying the largest containers.
            kept = ReasoningSentenceNER.select(annotation['native_unique_entities'], annotation['candidate_count'])
            spans = span_index(kept)
            identity = dict(annotation['provider'], protocol=ReasoningSentenceNER.protocol,
                            containment=ReasoningSentenceNER.containment)
            return dict(annotation, protocol=ReasoningSentenceNER.protocol, provider=identity,
                        entities=kept, unique_entities=kept, r_entities=kept,
                        span_types=spans, r_span_types=spans, containment_removed=[],
                        source_sha256=digest([text, annotation['tokens'], annotation['candidates'], identity]))
        return static_value('whole_sentence_s_reasoning_v1', (annotation,), ReasoningSentenceNER.protocol, project)
    return annotation


def _model_ner_provider(schema):
    identities = [v['ner_provider'] for v in schema.values() if 'ner_provider' in v]
    if (any(v.get('global_concept_protocol') for v in schema.values())
            and len(identities) != len(schema)):
        raise ValueError('Global Concepts need a complete Stanza NER identity')
    if identities and any(p != identities[0] for p in identities):
        raise ValueError('NER provider differs from the frozen Concept schema')
    return identities[0] if identities else None


def validate_model_ner(schema, annotation, *, text=None, allow_reasoning=False):
    """Validate once per immutable input, not once per MC/phase/tree.

    Public/strict scopes still check changed content. The trusted run owns
    fixed input certificates; replacing an input requires a new validation.
    """
    provider = static_value('model_ner_schema', (schema,), None,
                            lambda: _model_ner_provider(schema))
    observed = annotation.get('provider') if isinstance(annotation,dict) else None
    protocol = annotation.get('protocol') if isinstance(annotation,dict) else None
    if protocol == TRAINING_MC_VIEW:
        require_training_mc()
        if not allow_reasoning:
            raise ValueError('Training MC details cannot replace native K1 for R')
    if protocol == ReasoningSentenceNER.protocol or protocol in SNIPS_VIEWS:
        if not allow_reasoning:
            raise ValueError('Filtered whole-sentence S cannot replace raw ranked training details for R')
        if protocol in SNIPS_VIEWS and tuple(observed['task_roc']) != schema_roc(schema):
            raise ValueError('Sentence NE does not belong to the model ROC')
        observed = ReasoningSentenceNER.training_identity(observed)
        if protocol == SNIPS_REASONING_VIEW:
            provider = reasoning_identity(provider)
    if provider is not None and observed != provider:
        raise ValueError('NER provider differs from the frozen Concept schema')
    if provider is not None or text is not None:
        # Share the existing validator/certificate with sf_units and the
        # public BIO entry, rather than independently rebuilding NE entities.
        from learning_stage.concept_identification import validate_ner_annotation
        validate_ner_annotation(annotation['text'] if text is None else text, annotation)


def local_types(tree, ner, report, seed_ne_bios=None):
    """Project the frozen sentence decision onto this tree. No second role veto."""
    starts={a:i for i,(a,b) in enumerate(tree['spans'])}
    ends={b:i+1 for i,(a,b) in enumerate(tree['spans'])}
    out={}
    for bio, types in _accepted_ne(ner, report):
        if seed_ne_bios is not None and bio not in seed_ne_bios: continue
        a,b=map(int,bio.split(':'))
        if a in starts and b in ends:
            out[tuple(range(starts[a],ends[b]))]=tuple(types)
    return out


# Stanza CRF decoding and provider lifecycle.
DECODER = 'exact-kbest-viterbi-stanza-score-v1'
PREDICT_TAGSET = 0
LIMIT = learning.NER_TOP_K
PROTOCOL = SNIPS_RAW
_ENGINES = WeakValueDictionary()


def kbest_viterbi(scores, transitions, k):
    """O(T*C*C*K), O(T*C*K) backpointers; never enumerate label worlds.

    Stable predecessor ordering agrees with native argmax for the top path,
    including ties. Accumulation retains the model dtype (normally float32).
    """
    import numpy as np
    scores, transitions = np.asarray(scores), np.asarray(transitions)
    if (scores.ndim != 2 or not all(scores.shape) or k < 1 or type(k) is not int
            or transitions.shape != (scores.shape[1], scores.shape[1])
            or not np.issubdtype(scores.dtype, np.floating)
            or transitions.dtype != scores.dtype
            or not np.isfinite(scores).all() or not np.isfinite(transitions).all()):
        raise ValueError('Invalid CRF emissions/transitions')
    length, count = scores.shape
    previous = np.full((count, k), -np.inf, dtype=scores.dtype)
    previous[:, 0] = scores[0]
    back = []
    for t in range(1, length):
        candidates = (previous[:, :, None] + transitions[:, None, :]).reshape(count*k, count)
        # Select before adding the common current unary score, as native DP.
        indices = np.argsort(-candidates, axis=0, kind='stable')[:k]
        previous = (np.take_along_axis(candidates, indices, axis=0) + scores[t]).T
        back.append(indices.T)
    order = np.argsort(-previous.reshape(-1), kind='stable')[:k]
    result = []
    for flat in order:
        tag, rank = divmod(int(flat), k)
        score = float(previous[tag, rank])
        if not math.isfinite(score):
            continue
        path = [tag]
        for pointers in reversed(back):
            tag, rank = divmod(int(pointers[tag, rank]), k)
            path.append(tag)
        result.append((list(reversed(path)), score))
    return result


def _normalise(ids, vocabulary):
    # This is Stanza Trainer.predict's public-output repair, not DA.
    from stanza.models.common.vocab import VOCAB_PREFIX_SIZE
    from stanza.models.ner.trainer import fix_singleton_tags
    return fix_singleton_tags([vocabulary[max(i, VOCAB_PREFIX_SIZE)] for i in ids])


def comma_bounds(text, lo, hi):
    """Trim edge commas in the original text coordinates. Never split internal punctuation."""
    while lo < hi and (text[lo] in ',，' or text[lo].isspace()):
        lo += 1
    while lo < hi and (text[hi - 1] in ',，' or text[hi - 1].isspace()):
        hi -= 1
    return lo, hi


def _entities(text, tokens, candidates, vocabulary, *, article_policy, select=None):
    from stanza.models.ner.utils import decode_from_bioes
    if article_policy != PRESERVE_ARTICLE_POLICY:
        raise ValueError('Unknown NE boundary policy')
    found = {}
    for c in candidates:
        tags = _normalise(c['tag_ids'], vocabulary)
        if c['labels'] != tags:
            raise ValueError('Candidate BIOES differs from native path and singleton repair')
        for e in decode_from_bioes(tags):
            lo, hi = tokens[e['start']]['start'], tokens[e['end']]['end']
            lo, hi = comma_bounds(text, lo, hi)
            if lo == hi:
                continue
            item = found.setdefault((lo, hi, e['type']), dict(start=lo, end=hi,
                text=text[lo:hi], type=e['type'], candidate_ranks=[]))
            item['candidate_ranks'].append(c['rank'])
    native = [found[key] for key in sorted(found)]
    if select is not None:
        # Native paths remain available for auditing. All matcher views see only the selected pairs.
        kept = select(native, len(candidates))
        return dict(native_unique_entities=native, unique_entities=kept, entities=kept,
                    containment_removed=[], article_trimming=[], article_policy=article_policy)
    unique = native
    retained, removed = maximal_entities(unique)
    return dict(native_unique_entities=native, unique_entities=unique, entities=retained,
                containment_removed=removed, article_trimming=[], article_policy=article_policy)


def _from_candidates(text, tokens, candidates, provider, *, protocol, limit, validator, article_policy, select=None):
    result = dict(protocol=protocol, text=text, provider=deepcopy(provider), tokens=deepcopy(tokens),
        candidates=deepcopy(candidates), candidate_limit=limit, candidate_count=len(candidates),
        gold_labels_used=False, private_da_used=False, fusion=False, exact_entity_spans_only=True,
        **_entities(text, tokens, candidates, provider['tag_vocabulary'], article_policy=article_policy, select=select))
    result['span_types'] = span_index(result['entities'])
    # Shared finalized geometry for R/S. Induction votes use unique_entities
    # (after the declared boundary policy, before cross-candidate containment).
    result['r_entities'] = result['entities']
    result['r_span_types'] = result['span_types']
    result['source_sha256'] = digest([text, tokens, candidates, provider])
    validator(text, result)
    return result


def _validate_annotation(text, annotation, *, protocol, model, limit, article_policy,
                         select=None, containment='same_type_keep_maximal'):
    if (not isinstance(annotation, dict) or annotation.get('protocol') != protocol
            or annotation.get('text') != text or annotation.get('gold_labels_used') is not False
            or annotation.get('private_da_used') is not False or 'training_da' in annotation
            or annotation.get('fusion') is not False or annotation.get('exact_entity_spans_only') is not True
            or annotation.get('candidate_limit') != limit):
        raise ValueError(f'Expected Stanza {model} R/S top-{limit} with no NE DA; rebuild NER cache')
    p = annotation['provider']
    if (p.get('protocol') != protocol or p.get('library') != 'stanza' or p.get('model') != model
            or p.get('candidate_limit') != limit or p.get('decoder') != DECODER
            or p.get('containment') != containment or p.get('article_policy') != article_policy
            or p.get('tokenize_no_ssplit') is not True or p.get('library_version') != STANZA_VERSION
            or p.get('predict_tagset') != PREDICT_TAGSET):
        raise ValueError('Wrong Stanza OntoNotes model/decoder identity')
    vocabulary = p.get('tag_vocabulary', [])
    from stanza.models.common.vocab import VOCAB_PREFIX, VOCAB_PREFIX_SIZE
    if (vocabulary[:VOCAB_PREFIX_SIZE] != VOCAB_PREFIX or vocabulary[VOCAB_PREFIX_SIZE:VOCAB_PREFIX_SIZE+1] != ['O']
            or len(vocabulary) != len(set(vocabulary))
            or any(not isinstance(tag, str) or tag != 'O' and
                   (tag[:2] not in ('B-', 'I-', 'E-', 'S-') or not tag[2:])
                   for tag in vocabulary[VOCAB_PREFIX_SIZE:])):
        raise ValueError('Invalid native OntoNotes tag vocabulary')
    tokens = annotation['tokens']
    previous = 0
    for token in tokens:
        lo, hi = token['start'], token['end']
        if (type(lo) is not int or type(hi) is not int or not previous <= lo < hi <= len(text)
                or text[previous:lo].strip() or token['text'] != text[lo:hi]):
            raise ValueError('Stanza tokens do not cover the unchanged input')
        previous = hi
    if not tokens or text[previous:].strip():
        raise ValueError('Missing sentence token geometry')
    candidates = annotation['candidates']
    expected_count = limit
    if select is not None or protocol in RAW_PROTOCOLS:
        # A short sentence may have fewer distinct native paths than the requested K.
        capacity = 1
        for _ in tokens:
            capacity *= len(vocabulary)
            if capacity >= limit:
                break
        expected_count = min(capacity, limit)
    if len(candidates) != expected_count or annotation.get('candidate_count') != expected_count:
        raise ValueError(f'Expected exactly {expected_count} complete CRF paths')
    previous_score, seen = math.inf, set()
    for rank, c in enumerate(candidates, 1):
        ids, score = c['tag_ids'], c['native_score']
        if (c['rank'] != rank or len(ids) != len(tokens)
                or any(type(i) is not int or not 0 <= i < len(vocabulary) for i in ids)
                or tuple(ids) in seen or type(score) not in (int, float)
                or not math.isfinite(score) or score > previous_score):
            raise ValueError('Invalid ranked complete Stanza CRF paths')
        seen.add(tuple(ids)); previous_score = score
    expected = _entities(text, tokens, candidates, vocabulary, article_policy=article_policy, select=select)
    r_entities = expected['entities']
    if (any(annotation.get(k) != v for k, v in expected.items())
            or annotation.get('r_entities') != r_entities
            or annotation.get('r_span_types') != span_index(r_entities)
            or annotation.get('span_types') != span_index(expected['entities'])
            or annotation.get('source_sha256') != digest([text, tokens, candidates, p])):
        raise ValueError('NE output differs from the ranked native sequences')
    return p


def candidate_votes_at_span(annotation, lo, hi):
    """Type -> distinct supporting ranks, before cross-path maximal-span pruning.

    Call on a validated sentence. A decoded path is one observation (possibly
    O); other entities elsewhere on that path cannot vote for this occurrence.
    """
    votes = {}
    for e in annotation['unique_entities']:
        hit = (e['start'], e['end']) == (lo, hi)
        if hit:
            votes.setdefault(e['type'], set()).update(e['candidate_ranks'])
    return votes


def types_at_span(annotation, lo, hi, *, for_r=False):
    """Read the native types at this exact BIO; never synthesize a new boundary."""
    return tuple(sorted({e['type'] for e in annotation['unique_entities']
                         if (e['start'], e['end']) == (lo, hi)}))


class _Engine:
    def __init__(self, pipeline, identity):
        self.pipeline, self.identity = pipeline, identity
        self.lock = RLock()


def prefix_length(scores, threshold):
    """Retain the longest prefix within the threshold of the best complete sequence."""
    if not scores or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in scores):
        raise ValueError('Missing or non-finite native NER score')
    if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError('Invalid first-to-current score threshold')
    for rank, (left, right) in enumerate(zip(scores, scores[1:]), 1):
        if right > left:
            raise ValueError('NER paths must be ordered by descending native score')
        if scores[0] - right > threshold:
            return rank
    return len(scores)


def validate_annotation(text, annotation):
    limit = annotation.get('candidate_limit')
    if limit not in _RAW_LIMITS:
        raise ValueError('Unsupported native NER beam size')
    return _validate_annotation(text, annotation, protocol=raw_protocol(limit), model=MODEL,
                                limit=limit, article_policy=PRESERVE_ARTICLE_POLICY)


def from_candidates(text, tokens, candidates, provider):
    return _from_candidates(text, tokens, candidates, provider,
        protocol=PROTOCOL, limit=LIMIT, validator=validate_annotation, article_policy=PRESERVE_ARTICLE_POLICY)


def model_directory(model_dir=None):
    if model_dir is None:
        return paths.NER_DIR
    return (paths.PROJECT_ROOT / model_dir).resolve()


class StanzaDefaultRankedNER:
    """One local OntoNotes model shared by live providers; independent result caches."""
    containment = 'same_type_keep_maximal'
    article_policy = PRESERVE_ARTICLE_POLICY
    model = MODEL
    protocol = PROTOCOL
    limit = LIMIT
    choose_model_directory = staticmethod(model_directory)
    build_annotation = staticmethod(from_candidates)
    validate_annotation = staticmethod(validate_annotation)

    def __init__(self, model_dir=None, *, cache_dir=None, memory_entries=128):
        self.model_dir = model_dir
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.memory_entries = memory_entries
        self._pipeline = None
        self._memory = OrderedDict()
        self._lock = RLock()

    def prepare(self):
        """Load the local model before preparing the task.

        Keep the same pipeline for subsequent inference: this preflight neither
        downloads models nor runs a sentence or creates a result cache.
        """
        with self._lock:
            self._start()
            return deepcopy(self.identity)

    def _backbone_options(self):
        from stanza.models.common.foundation_cache import FoundationCache
        root = paths.STANZA_DA_DIR / 'electra'
        cache = FoundationCache(local_files_only=True)
        cache.load_bert(str(root), local_files_only=True)
        cache.bert['google/electra-large-discriminator'] = cache.bert[str(root)]
        return {'foundation_cache': cache}

    def _start(self):
        if self._pipeline is not None:
            return
        root = self.choose_model_directory(self.model_dir).resolve()
        key = (os.getpid(), str(root), self.protocol, self.model,
               self.limit, self.article_policy)
        with STANZA_INIT_LOCK:
            engine = _ENGINES.get(key)
            if engine is None:
                self._load_model()
                engine = _Engine(self._pipeline, deepcopy(self.identity))
                _ENGINES[key] = engine
            self._engine = engine
            self._pipeline = engine.pipeline
            self.identity = deepcopy(engine.identity)

    def _load_model(self):
        stanza = require_stanza()
        root = self.choose_model_directory(self.model_dir)
        required = ('resources.json', 'en/tokenize/combined.pt', 'en/ner/'+self.model+'.pt')
        missing = [name for name in required if not (root/name).is_file()]
        hint = 'Check NER_DIR in nlp_module/NLP_settings.py. Models are not downloaded automatically.'
        if missing:
            raise ValueError(f'Missing NER resources in {root}: {", ".join(missing)}. {hint}')
        options = dict(lang='en', dir=str(root), package=None,
            processors={'tokenize': 'combined', 'ner': self.model}, use_gpu=False,
            download_method=None, verbose=False, tokenize_no_ssplit=True, ner_batch_size=1)
        backbone_options = self._backbone_options()
        options.update(backbone_options)
        try:
            pipeline = stanza.Pipeline(**options)
        except FileNotFoundError as error:
            raise ValueError(f'Missing NER dependency in {root}: {error}. {hint}') from error
        processor = pipeline.processors['ner']
        if len(processor.trainers) != 1 or len(processor.model_paths) != 1:
            raise ValueError('Ranked paths require one OntoNotes model, not multiple taggers')
        trainer = processor.trainers[0]
        if Path(processor.model_paths[0]).name != self.model+'.pt' or trainer.args.get('predict_tagset', 0) != 0:
            raise ValueError('Wrong OntoNotes package/tagset')
        vocabulary = list(trainer.vocab['tag'].items(0))
        self.identity = dict(protocol=self.protocol, library='stanza', library_version=stanza.__version__,
            model=self.model,
            candidate_limit=self.limit, decoder=DECODER, tag_vocabulary=vocabulary,
            containment=self.containment, article_policy=self.article_policy, tokenize_no_ssplit=True)
        self.identity['predict_tagset'] = PREDICT_TAGSET
        self._pipeline = pipeline

    def _emissions(self, text):
        import torch
        from stanza.models.ner.data import DataLoader
        from stanza.models.ner.trainer import unpack_batch
        processor = self._pipeline.processors['ner']
        trainer, config = processor.trainers[0], processor.configs[0]
        with torch.inference_mode():
            document = self._pipeline(text, processors=['tokenize'])
            if len(document.sentences) != 1:
                raise ValueError('Expected one unsplit input, not per-sentence candidate products')
            tokens = [dict(text=t.text, start=t.start_char, end=t.end_char) for t in document.sentences[0].tokens]
            batches = DataLoader(document, 1, config, vocab=trainer.vocab, evaluation=True,
                                 preprocess_tags=False, bert_tokenizer=trainer.model.bert_tokenizer)
            if len(batches) != 1:
                raise ValueError('Expected one complete-sentence NER batch')
            inputs, orig, word_orig, char_orig, lens, wordlens, charlens, offsets = unpack_batch(
                batches[0], next(trainer.model.parameters()).device)
            word, wordchars, wordchars_mask, chars, tags = inputs
            trainer.model.eval()
            _, logits, transitions = trainer.model(word, wordchars, wordchars_mask, tags,
                word_orig, lens, wordlens, chars, offsets, charlens, char_orig)
        if (len(logits) != len(transitions) or len(logits) != len(trainer.vocab['tag'].lens())
                or not logits or orig != [0] or lens != [len(tokens)]):
            raise ValueError('Unsupported multi-head/batch Stanza output')
        scores = logits[0][0, :lens[0]].detach().cpu().numpy()
        transition = transitions[0].detach().cpu().numpy()
        return tokens, scores, transition

    def _infer(self, text):
        with self._engine.lock:
            from stanza.models.common.crf import viterbi_decode
            tokens, scores, transition = self._emissions(text)
            paths = kbest_viterbi(scores, transition, k=self.limit)
            native, score = viterbi_decode(scores, transition)
            if paths[0][0] != list(native) or paths[0][1] != float(score):
                raise ValueError('Top-1 differs from Stanza native Viterbi; refuse output')
            candidates = [dict(rank=i, tag_ids=ids, native_score=score,
                labels=_normalise(ids, self.identity['tag_vocabulary'])) for i, (ids, score) in enumerate(paths, 1)]
            return self.build_annotation(text, tokens, candidates, self.identity)

    def __call__(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('NER requires a nonempty original sentence')
        with self._lock:
            self._start()
            key = digest([self.identity, text])
            if key in self._memory:
                self._memory.move_to_end(key)
                return deepcopy(self._memory[key])
            if self.cache_dir is None:
                result = self._infer(text)
            else:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                path = self.cache_dir/(key+'.json.gz')
                with FileLock(self.cache_dir / (key + '.lock')):
                    if path.exists():
                        with gzip.open(path, 'rt', encoding='utf-8') as stream:
                            result = json.load(stream)
                        self.validate_annotation(text, result)
                        if result['provider'] != self.identity:
                            raise ValueError('NER cache belongs to a different model')
                    else:
                        result = self._infer(text)
                        pending = path.with_suffix('.pending')
                        with gzip.open(pending, 'wt', encoding='utf-8') as stream:
                            json.dump(result, stream, ensure_ascii=False)
                        pending.replace(path)
            if self.memory_entries > 0:
                self._memory[key] = deepcopy(result)
                while len(self._memory) > self.memory_entries:
                    self._memory.popitem(last=False)
            return result

    def close(self):
        with self._lock:
            self._pipeline = None
            self._memory.clear()
            self._engine = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


SNIPSRankedNER = StanzaDefaultRankedNER


class ReasoningRankedNER(SNIPSRankedNER):
    """Decode the same number of raw NER paths for every SNIPS task."""
    limit = reasoning_config.NER_TOP_K
    protocol = raw_protocol(limit)

    @classmethod
    def build_annotation(cls, text, tokens, candidates, provider):
        return _from_candidates(text, tokens, candidates, provider, protocol=cls.protocol,
            limit=cls.limit, validator=validate_annotation, article_policy=cls.article_policy)


class ReasoningSentenceNER(StanzaDefaultRankedNER):
    """Shared whole-sentence S policy for MC and Reasoning, not R induction or parent fragments."""
    limit = 100
    containment = 'joint-span-type-votes-pf-ge-one-tenth-greedy-nonoverlap-v1'
    protocol = 'stanza-ontonotes-ww-multi-charlm-reasoning-k100-pf01-nonoverlap-v1'

    @staticmethod
    def select(pairs, count):
        kept = []
        # _entities supplies one supporting rank per complete path, in rank order.
        for e in sorted(pairs, key=lambda e: (-len(e['candidate_ranks']),e['candidate_ranks'][0],
                                              e['start'],e['end'],e['type'])):
            if 10 * len(e['candidate_ranks']) < count:
                break
            if not any(e['start'] < old['end'] and old['start'] < e['end'] for old in kept):
                kept.append(e)
        return sorted(kept, key=lambda e: (e['start'],e['end'],e['type']))

    @classmethod
    def validate_annotation(cls, text, annotation):
        view = annotation.get('protocol')
        if view in SNIPS_VIEWS:
            roc = annotation['provider'].get('task_roc')
            if not isinstance(roc,list) or any(not isinstance(t,str) for t in roc) or roc != sorted(set(roc)):
                raise ValueError('Invalid SNIPS Task ROC in sentence view')
            limit = annotation['provider'].get('candidate_limit')
            if limit not in _RAW_LIMITS:
                raise ValueError('Unsupported SNIPS candidate limit')
            top_k=annotation['provider'].get('blind_top_k')
            if top_k is not None and (view!=SNIPS_REASONING_VIEW or type(top_k) is not int or not 1<=top_k<=limit):
                raise ValueError('Invalid blind NER beam limit')
            source = annotation['text']
            if source != text:
                if strip_terminal_punctuation(source) != text:
                    raise ValueError('NER and syntax refer to different sentences')
            select=lambda pairs,n:select_roc_entities(sentence_entities(pairs, source),n,roc,view=view,
                                                    top_k=top_k)
            p = _validate_annotation(source,annotation,protocol=view,model=MODEL,limit=limit,
                article_policy=PRESERVE_ARTICLE_POLICY,select=select,
                containment=SNIPS_VIEWS[view])
            return p
        p = _validate_annotation(text, annotation, protocol=cls.protocol, model=MODEL,
            limit=cls.limit, article_policy=PRESERVE_ARTICLE_POLICY, select=cls.select, containment=cls.containment)
        return p

    @classmethod
    def build_annotation(cls, text, tokens, candidates, provider):
        return _from_candidates(text,tokens,candidates,provider,protocol=cls.protocol,limit=cls.limit,
            validator=cls.validate_annotation,article_policy=PRESERVE_ARTICLE_POLICY,select=cls.select)

    @classmethod
    def training_identity(cls, provider):
        view = provider.get('protocol')
        if view in SNIPS_VIEWS:
            limit = provider.get('candidate_limit')
            if limit not in _RAW_LIMITS:
                raise ValueError('Unsupported SNIPS candidate limit')
            if (provider.get('candidate_limit'),provider.get('containment')) != (limit,SNIPS_VIEWS[view]):
                raise ValueError('Invalid SNIPS sentence NE provider')
            p = dict(provider, protocol=raw_protocol(limit), containment=StanzaDefaultRankedNER.containment)
            del p['task_roc']
            p.pop('blind_top_k',None)
            return p
        # Change only the observation policy; weights, tokenizer, vocabulary and all other provenance must agree.
        if (provider['protocol'],provider['candidate_limit'],provider['containment']) != (cls.protocol,cls.limit,cls.containment):
            raise ValueError('Invalid whole-sentence Reasoning provider')
        return dict(provider,protocol=PROTOCOL,candidate_limit=LIMIT,containment=StanzaDefaultRankedNER.containment)
