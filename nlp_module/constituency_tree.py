"""Constituency Trees — original PTB trees shared by both candidate checks."""
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import tempfile
from nlp_module.NLP_settings import CONSTITUENCY_TOP_K

from nlp_module.NLP_stanza_toolkit import (
    CT_STANZA_DA, StanzaDAParserClient, backend_identity, tree_string_to_node,
)


_BLIND_PTB_SESSION = ContextVar('blind_ptb_session', default=None)


class _BlindPTBSession:
    """One lazy decoder per MC worker, with run-local immutable details.

    Cache only the blind parser output, never Concept decisions or S/R hits.
    Disk storage is shared by root matching and verification within learn_cover's
    temporary directory. A small serialized LRU avoids retaining all parsed trees.
    """
    def __init__(self, directory):
        self.directory = Path(directory) if directory is not None else None
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
        self.client = StanzaDAParserClient(None, classpath='')
        self.memory = OrderedDict()
        self.identity = backend_identity(CT_STANZA_DA)
        self.decoded = self.hits = 0

    def candidates(self, tagged):
        request = dict(tagged=tagged, req=[], draws=0, seed=0, width=max(32, 2*CONSTITUENCY_TOP_K), keep=CONSTITUENCY_TOP_K)
        key = hashlib.sha256(json.dumps(dict(model=self.identity, request=request),
            ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        path = self.directory / (key+'.json') if self.directory is not None else None
        encoded = self.memory.pop(key, None)
        if encoded is None and path is not None and path.is_file():
            encoded = path.read_text(encoding='utf-8')
        if encoded is None:
            rows, _ = self.client._decode_tagged(request)
            encoded = json.dumps(rows[:CONSTITUENCY_TOP_K], ensure_ascii=False, separators=(',', ':'))
            self.decoded += 1
            if path is not None:
                # Concurrent duplicate sentences may publish the same details;
                # readers must never see a partially written JSON file.
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                        dir=self.directory, suffix='.tmp', delete=False) as stream:
                    temporary = Path(stream.name)
                    try:
                        stream.write(encoded)
                        stream.close()
                        os.replace(temporary, path)
                    finally:
                        temporary.unlink(missing_ok=True)
        else:
            self.hits += 1
        self.memory[key] = encoded
        if len(self.memory) > 8:
            self.memory.popitem(last=False)
        # Fresh objects: graph consumers cannot mutate details for later callers.
        return [(tree_string_to_node(r['tree']), r['score']) for r in json.loads(encoded)]

    def close(self):
        self.client._close_model()
        self.memory.clear()


@contextmanager
def blind_ptb_session(directory=None):
    session = _BlindPTBSession(directory)
    token = _BLIND_PTB_SESSION.set(session)
    try:
        yield session
    finally:
        _BLIND_PTB_SESSION.reset(token)
        session.close()


def blind_ptb_candidates(tagged, parser=None):
    """Share the live worker; cached/offline syntax callers need no Java tokenizer here."""
    if hasattr(parser, 'cached_constituents'):
        return parser.cached_constituents(tagged)
    client = getattr(parser, 'client', None)
    if client is not None:
        return client.scored_blind_constituents(tagged)
    session = _BLIND_PTB_SESSION.get()
    if session is not None:
        return session.candidates(tagged)
    owned = StanzaDAParserClient(None, classpath='')
    try:
        return owned.scored_blind_constituents(tagged)
    finally:
        owned._close_model()


# Repeated centre/segment queries usually refer to the same immutable tree.
# Bound retention to one tree (including the identity of its tokenization).
_last = None


def geometry(text, tree):
    global _last
    node, spans = tree['node'], tree['spans']
    cached = _last
    if cached and cached[0] is node and cached[1] is spans and cached[2] == text:
        return cached[3]
    raw = {}
    cursor = 0

    def walk(branch):
        nonlocal cursor
        start = cursor
        kids = branch['children']
        if len(kids) == 1 and isinstance(kids[0], str):
            cursor += 1
            return  # preterminal POS is not a phrase, even for a single word
        if not kids or not all(isinstance(child, dict) for child in kids):
            raise ValueError('Malformed constituency tree')
        for child in kids:
            walk(child)
        if branch['label'] not in ('', 'ROOT', 'TOP', '?', 'UNKNOWN'):
            # Postorder: for identical raw extents only the innermost node votes.
            raw.setdefault((start, cursor), branch['label'])

    walk(node)
    if cursor != len(spans):
        raise ValueError('Constituency leaves and token spans differ')
    entities = [dict(start=spans[a][0], end=spans[b-1][1], type=tag,
                     text=text[spans[a][0]:spans[b-1][1]]) for (a,b), tag in raw.items()]
    starts = {a:i for i,(a,b) in enumerate(spans)}
    ends = {b:i for i,(a,b) in enumerate(spans)}
    ordered, pool = [], {}
    for e in entities:
        a, b, tag = e['start'], e['end'], e['type']
        ordered.append((a,b,tag))
        pool.setdefault(tuple(range(starts[a], ends[b]+1)), set()).add(tag)
    result = ordered, {ids:tuple(sorted(tags)) for ids,tags in pool.items()}
    _last = (node, spans, text, result)
    return result


def phrase_pool(text, tree):
    return geometry(text, tree)[1]


def constituency_trees(text, trees, constituents=None, decode=None):
    if not trees:
        return [], []
    seed = trees[0]
    if constituents is not None:
        spans, raw = constituents(text, seed)
    else:
        spans = seed['spans']
        raw = (decode or blind_ptb_candidates)(
            [(text[a:b], p) for (a,b),p in zip(spans, seed['pos'], strict=True)])
    return spans, raw[:CONSTITUENCY_TOP_K]


def constituent_nodes(root):
    """Retain all constituent nodes, including POS leaves, in token coordinates."""
    (nodes, words, tags) = ([], [], [])

    def visit(raw):
        label = raw['label'].split('=')[0]
        pieces = label.split('-') if not label.startswith('-') else [label]
        n = dict(cat=pieces[0], functions=set(pieces[1:]), start=len(words), children=[])
        if isinstance(raw['children'][0], str):
            n['word'] = raw['children'][0]
            words.extend(raw['children'])
            tags.extend([n['cat']] * len(raw['children']))
        else:
            n['children'] = [visit(c) for c in raw['children']]
        n['end'] = len(words)
        nodes.append(n)
        return n
    visit(root)
    return (nodes, words, tags)


def _proper_head(node):
    for child in reversed(node['children']):
        if child['cat'] in {'NN', 'NNS', 'NNP', 'NNPS', 'NX', 'POS', 'JJR'}:
            return child['cat'] in {'NNP', 'NNPS'}
    return next((_proper_head(c) for c in node['children'] if c['cat'] in {'NP', 'NML'}), False)


_PHRASES = {'NP', 'ADJP', 'ADVP', 'QP', 'WHNP', 'WHADJP', 'WHADVP'}


def index_constituents(spans, trees, pool):
    """Parse each original tree once. Both checks share the nodes, never the votes."""
    analyses = []
    for tree, _ in trees:
        nodes, words, _ = constituent_nodes(tree)
        if len(words) != len(spans):
            raise ValueError('CT tokens do not match the sentence spans')
        tags = defaultdict(set)
        for node in nodes:
            if node['cat'] not in _PHRASES:
                continue
            p = spans[node['start']][0], spans[node['end'] - 1][1]
            if p in pool:
                tags[p].add(node['cat'])
                if node['cat'] == 'NP' and _proper_head(node):
                    tags[p].add('NP:proper')
        analyses.append((nodes, tags))
    return analyses
