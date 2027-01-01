"""Direct Stanza dependency DA on canonical tokens. A separate, unconditioned
PTB analysis supplies phrase POS only; it never supplies dependency edges."""

from __future__ import annotations
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STANZA_VERSION = '1.13.0'
STANZA_DA_ASSETS = (
    'resources_1.13.0.json',
    'ptb3-revised_electra-large.pt',
    'aux/pretrain/conll17.pt',
    'aux/forward_charlm/1billion.pt',
    'aux/backward_charlm/1billion.pt',
    'electra/config.json',
    'electra/pytorch_model.bin',
    'electra/tokenizer.json',
    'electra/tokenizer_config.json',
    'electra/vocab.txt',
)


def require_stanza():
    """NER, UD and the CT worker use the same Python package."""
    import stanza
    if stanza.__version__ != STANZA_VERSION:
        raise RuntimeError(f'Expected Stanza {STANZA_VERSION}, found {stanza.__version__}. '
                           'Run python -m pip install -r requirements.txt.')
    return stanza


def download_models():
    """Explicit first-time setup; Learning and Reasoning never call this."""
    from tempfile import TemporaryDirectory
    stanza = require_stanza()
    from stanza.resources.common import request_file
    from stanza.resources.installation import install_corenlp
    from nlp_module.NLP_settings import NER_DIR, DEPENDENCY_DIR, STANZA_DA_DIR, CORENLP_DIR
    from nlp_module.NLP_settings import DEPENDENCY_PACKAGES, NER_MODEL

    # NER and UD use the v1.12.0 resources with Stanza 1.13.0.
    for root, processors in (
        (NER_DIR, {'tokenize': 'combined', 'ner': NER_MODEL}),
        (DEPENDENCY_DIR, dict(DEPENDENCY_PACKAGES)),
    ):
        stanza.download('en', model_dir=str(root), package=None,
                        processors=processors, resources_version='1.12.0')

    assets = STANZA_DA_DIR
    model_url = 'https://huggingface.co/stanfordnlp/stanza-en/resolve/v1.13.0/models/'
    electra_url = ('https://huggingface.co/google/electra-large-discriminator/resolve/'
                   'c13c3df7efadc2162f42588bd28eb4e187d602a5/')
    for name in STANZA_DA_ASSETS:
        path = assets / name
        if path.is_file():
            continue
        if name.startswith('electra/'):
            url = electra_url + name.removeprefix('electra/')
        elif name.startswith('aux/'):
            url = model_url + name.removeprefix('aux/')
        elif name.endswith('.json'):
            url = 'https://raw.githubusercontent.com/stanfordnlp/stanza-resources/main/' + name
        else:
            url = model_url + 'constituency/' + name
        request_file(url, str(path), raise_for_status=True)

    core = CORENLP_DIR
    jars = ('stanford-corenlp-4.5.10.jar', 'stanford-corenlp-4.5.10-models.jar')
    if not all((core / name).is_file() for name in jars):
        # Stanza skips nonempty directories, even if they only contain a placeholder.
        core.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=core.parent) as staging:
            print(f'Installing Stanford CoreNLP 4.5.10 in {core}', flush=True)
            install_corenlp(dir=staging, version='4.5.10', logging_level='ERROR')
            package = Path(staging)
            if not all((package / name).is_file() for name in jars):
                raise RuntimeError(f'CoreNLP 4.5.10 incomplete: {core}')
            files = list(package.iterdir())
            if any((core / item.name).exists() for item in files):
                raise FileExistsError(f'Incomplete CoreNLP installation in {core}')
            for item in files:
                item.rename(core / item.name)

    print(f'NER: {NER_DIR}\nUD: {DEPENDENCY_DIR}\nCT: {assets}\nCoreNLP: {core}')


# Setup/help exits before importing parser classes or starting any model/server.
if __name__ == '__main__' and sys.argv[1:2] in (['--download-models'], ['--help'], ['-h']):
    import argparse
    parser = argparse.ArgumentParser(description='Download the pinned local NLP resources.')
    parser.add_argument('--download-models', action='store_true',
                        help='Download NER, UD, CT and ELECTRA models and CoreNLP 4.5.10')
    if parser.parse_args().download_models:
        download_models()
    raise SystemExit(0)


from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from nlp_module.universal_dependency import basic_native, dependency_edges, direct_kbest, validate_constraints
from base64 import b64encode
from contextvars import ContextVar
from unicodedata import category
from nlp_module import NLP_settings as paths
from nlp_module.NLP_settings import (
    CORENLP_MEMORY,
    CORENLP_THREADS as DEFAULT_CORENLP_THREADS,
    CT_THREADS,
    CONSTITUENCY_TOP_K,
    DEPENDENCY_PACKAGES,
    DEPENDENCY_TOP_K as K_BEST,
    PARSER_TIMEOUT_MS,
)
from typing import Any, List, Mapping, Sequence, Tuple
from urllib.parse import urlparse
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import threading

# ELECTRA loading temporarily changes torch.nn.Module parameter registration
# process-wide. Exclude other model constructors, not their forward passes.
STANZA_INIT_LOCK = threading.RLock()

LEXICAL_POLICY = "surface_except_mwe_v1"


def normal(value):
    return " ".join(str("" if value is None else value).casefold().split())


def token_surface(tokens, index, fallback=""):
    if 0 <= index < len(tokens):
        row = tokens[index]
        if isinstance(row, Mapping):
            value = row.get("surface") or row.get("word") or row.get("text")
        elif isinstance(row, (list, tuple)):
            value = row[0] if row else ""
        else:
            value = row
        return normal(value or fallback)
    return normal(fallback)


def surface_tokens(text, spans):
    """Use the original character coordinates, not parser-normalized leaves."""
    return [normal(text[start:end]) for start, end in spans]


def allows_span(indices, mwes):
    """A candidate may contain a whole MWE, never just part of it."""
    ids = set(indices)
    return bool(ids) and all(not ids.intersection(m['indices'])
                             or set(m['indices']) <= ids for m in mwes)


MATCH_BOUNDARY_POLICY = 'ct-phrases-and-original-mask-v21'
SENTENCE_INPUT_POLICY = "original-ner-terminal-punctuation-free-syntax-v2"


def strip_terminal_punctuation(text):
    """Syntax and evaluation use a prefix; NER keeps the original utterance."""
    end = len(text)
    while end and text[end - 1].isspace():
        end -= 1
    if not end or not category(text[end - 1]).startswith("P"):
        return text  # No terminal punctuation: even trailing whitespace is unchanged.
    while end and (text[end - 1].isspace() or category(text[end - 1]).startswith("P")):
        end -= 1
    if not end:
        raise ValueError("No sentence content before terminal punctuation")
    return text[:end]


def project_sentence_row(row):
    """Project a labelled row onto the same prefix as blind Reasoning; never mutate the source."""
    source = row['text']
    text = strip_terminal_punctuation(source)
    if len(text) == len(source):
        return row
    limit = len(text)
    result = dict(row, text=text, source_text=source)
    if any(a['end'] > limit for a in row['entities']):
        projected = []
        for a in row['entities']:
            if a['end'] <= limit:
                projected.append(a)
                continue
            if a['end'] > len(source) or not 0 <= a['start'] < limit:
                raise ValueError(f"Cannot project annotation onto sentence input: {a!r}")
            clipped = dict(a, end=limit)
            if 'value' in a:
                clipped['value'] = text[a['start']:limit]
            projected.append(clipped)
        result.update(entities=projected, source_entities=row['entities'])
    return result


def ner_text(row):
    return row.get('source_text', row['text'])


_sutime_batch = ContextVar('sutime_spans', default=None)


def _sutime_extract(texts):
    texts = list(dict.fromkeys(texts))
    if not texts:
        return {}
    source = Path(__file__).with_name('java') / 'TimeSpans.java'
    data = b''.join(b64encode(text.encode()) + b'\n' for text in texts)
    result = subprocess.run(['java', '-Xmx900m', '-cp', str(paths.CORENLP_DIR / '*'), str(source)],
                            input=data, stdout=subprocess.PIPE, check=True)
    return {text: set(map(tuple, json.loads(line)))
            for text, line in zip(texts, result.stdout.splitlines(), strict=True)}


@contextmanager
def sutime_batch(texts):
    token = _sutime_batch.set(_sutime_extract(texts))
    try:
        yield
    finally:
        _sutime_batch.reset(token)


def time_spans(text):
    batch = _sutime_batch.get()
    return batch[text] if batch is not None else _sutime_extract([text])[text]


def _run_stanza_da_worker(assets):
    """Decode fixed tokens in a CT subprocess using the project interpreter."""
    import contextlib
    import json

    require_stanza()
    import torch
    from stanza.models.constituency.parse_transitions import (
        Shift, OpenConstituent, CloseConstituent, Dummy,
    )

    def completed_spans(node, start, completed):
        """Collect closed spans and return the next token position in the same walk."""
        if isinstance(node, str) or node.is_leaf():
            return start + 1
        end = start
        for child in node.children:
            end = completed_spans(child, end, completed)
        if not node.is_preterminal():
            completed.add((start, end))
        return end

    def snapshot(state, model):
        position = 0
        previous_start = None
        completed, opens = set(), []
        for node in state.all_constituents(model):
            if isinstance(node, Dummy):
                assert previous_start is not None
                opens.append(previous_start)
                previous_start = None
            else:
                previous_start = position
                position = completed_spans(node, position, completed)
        assert position == state.word_position
        return completed, opens

    def permits(transition, position, required, snap):
        completed, opens = snap
        unmet = [span for span in required if span not in completed]
        if isinstance(transition,Shift):
            for a,b in unmet:
                if position >= b:
                    return False
                if a < position < b and a not in opens:
                    return False
        elif isinstance(transition,CloseConstituent):
            start, end = opens[-1], position
            for a,b in required:
                if start<a<end<b or a<start<b<end:
                    return False
            for a,b in unmet:
                if start<=a and b<=end and (start,end)!=(a,b):
                    return False
        elif not isinstance(transition,OpenConstituent):
            raise NotImplementedError(type(transition).__name__)
        return True


    def options(model, state, logit, req):
        legal = [i for i,t in enumerate(model.transitions) if t.is_legal(state,model)]
        allowed = legal
        if req:
            snap = snapshot(state, model)
            allowed = [i for i in legal if permits(model.transitions[i], state.word_position, req, snap)]
        if not allowed:
            return [], [], []
        vals = logit[legal]
        norm = float(torch.logsumexp(vals,dim=0))
        raw = logit[allowed].tolist()
        return allowed,raw,[x-norm for x in raw]

    def sample(model, initial, req, draws, seed):
        # Share just one encoding of the sentence. Lane 0 is greedy, all others T=1.
        rng = torch.Generator().manual_seed(seed)
        active = [(i,initial,0.) for i in range(draws+1)]
        out = {}
        for _ in range(14*initial.sentence_length+40):
            if not active: break
            logits = model.forward([s for _,s,_ in active])
            nexts = []
            for (lane,s,score),lr in zip(active,logits):
                a,raw,lp = options(model,s,lr,req)
                if not a: continue
                k = max(range(len(a)),key=raw.__getitem__) if lane==0 else int(torch.multinomial(
                        torch.softmax(torch.tensor(raw,dtype=torch.float64),0),1,generator=rng))
                nexts.append((lane,s,model.transitions[a[k]],score+lp[k]))
            next_states = model.bulk_apply([x[1] for x in nexts],[x[2] for x in nexts],fail=True) if nexts else []
            active=[]
            for (lane,_,_,score),ns in zip(nexts,next_states):
                if ns.finished(model):
                    out[lane]=(str(ns.get_tree(model)),score)
                else: active.append((lane,ns,score))
        assert not active, "sampling step cap"
        return out

    def beam(model, initial, req, width, keep):
        active = [(initial,0.)]
        done={}
        for _ in range(14*initial.sentence_length+40):
            if not active: break
            if len(done)>=keep and max(p for _,p in active)<sorted(done.values(),reverse=True)[keep-1]:
                break
            logits=model.forward([s for s,_ in active])
            choices=[]
            for j,((s,score),lr) in enumerate(zip(active,logits)):
                a,_,lp = options(model,s,lr,req)
                choices.extend((score+v,j,i) for i,v in zip(a,lp))
            choices.sort(key=lambda x:(-x[0],x[1],x[2]))
            # Global beam at this transition depth. Not an exact grammar k-best.
            use=choices[:width]
            next_states=model.bulk_apply([active[j][0] for _,j,_ in use],
                                        [model.transitions[i] for _,_,i in use],fail=True) if use else []
            active=[]
            for (p,_,_),ns in zip(use,next_states):
                if ns.finished(model):
                    tree=str(ns.get_tree(model))
                    done[tree]=max(p,done.get(tree,-math.inf))
                else: active.append((ns,p))
        else:
            raise RuntimeError("beam step cap")
        return dict(sorted(done.items(),key=lambda x:-x[1])[:keep])

    def load(root):
        from stanza.models.common import bert_embedding
        from stanza.models.common.foundation_cache import FoundationCache, BertRecord
        from stanza.models.constituency.trainer import Trainer
        cfg = {'device':'cpu', 'wordvec_pretrain_file':str(root/'aux/pretrain/conll17.pt'),
               'charlm_forward_file':str(root/'aux/forward_charlm/1billion.pt'),
               'charlm_backward_file':str(root/'aux/backward_charlm/1billion.pt')}
        fc = FoundationCache(local_files_only=True)
        name = 'google/electra-large-discriminator'
        emb, tok = bert_embedding.load_bert(str(root/'electra'),local_files_only=True)
        bert_embedding.update_max_length(name,tok)
        fc.bert[name] = BertRecord(emb,tok,{})
        model = Trainer.load(str(root/'ptb3-revised_electra-large.pt'),args=cfg,load_optimizer=False,foundation_cache=fc).model.eval()
        if model.transition_scheme.name != 'IN_ORDER' or model.reverse_sentence:
            raise ValueError('Unexpected Stanza transition scheme')
        return model

    def decode(model, tagged, req, draws, seed, width, keep):
        req=[tuple(s) for s in req]
        initial=model.initial_state_from_words([tagged])[0]
        sampled=sample(model,initial,req,draws,seed)
        searched=beam(model,initial,req,width,keep) if keep else {}
        scores=dict(searched)
        for tree,score in sampled.values():
            scores[tree]=max(score,scores.get(tree,-math.inf))
        if not scores:
            raise ValueError('No Stanza parse satisfying all DA spans; no unconstrained fallback')
        return [[t,scores[t]] for t in sorted(scores,key=lambda t:(-scores[t],t))],len(searched)+len(sampled)

    protocol=sys.stdout
    def reply(x):
        protocol.write(json.dumps(x, ensure_ascii=False, allow_nan=False)+'\n')
        protocol.flush()
    with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
        torch.set_num_threads(CT_THREADS)
        torch.set_num_interop_threads(1)
        m=load(assets)
        reply({'ready': True})
        for line in sys.stdin:
            try: reply({'result': decode(m, **json.loads(line))})
            except Exception as exc: reply({'error': type(exc).__name__+': '+str(exc)})


if __name__ == '__main__' and sys.argv[1:2] == ['--da-worker']:
    _run_stanza_da_worker(Path(sys.argv[2]))
    raise SystemExit(0)


ROOT = Path(__file__).resolve().parents[1]
CT_STANZA_DA = 'stanza_da_electra113'
STANZA_DA = DEFAULT_CONSTITUENCY_BACKEND = 'stanza_direct_ud_da'
DEFAULT_CORENLP_HOME = paths.CORENLP_DIR
_CONVERTER_CLASSPATH = str(DEFAULT_CORENLP_HOME / '*')
CORENLP_RESOURCE_PROTOCOL = 'corenlp-basic-token-pos-v1'
CORENLP_TMP_DIR = ROOT / 'tmp/corenlp'

def _write_corenlp_server_properties(
    properties: Mapping[str, object],
) -> Path:
    """Write Stanza/CoreNLP runtime properties below the project's ``tmp/``.

    Passing a mapping to :class:`CoreNLPClient` makes Stanza create a
    ``corenlp_server-*.props`` file in the process working directory.  A
    stable properties path keeps every generated file in the project tmp
    tree and is safe for concurrent clients with different configurations.
    """
    import hashlib

    CORENLP_TMP_DIR.mkdir(parents=True, exist_ok=True)
    content = "".join(
        f"{key} = {value}\n\n"
        for key, value in sorted(properties.items())
    )
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    target = CORENLP_TMP_DIR / f"corenlp_server_{digest}.properties"
    if not target.is_file() or target.read_text(encoding="utf-8") != content:
        target.write_text(content, encoding="utf-8")
    return target


def tokenize_tree_string(tree_text: str) -> List[str]:
    return re.findall(r"\(|\)|[^\s()]+", tree_text)


def parse_tree_node(tokens: List[str], start: int = 0) -> Tuple[Any, int]:
    if start >= len(tokens) or tokens[start] != "(":
        raise ValueError("Invalid tree: expected '('")

    if start + 1 >= len(tokens):
        raise ValueError("Invalid tree: missing label")

    label = tokens[start + 1]
    children: List[Any] = []
    idx = start + 2

    while idx < len(tokens) and tokens[idx] != ")":
        if tokens[idx] == "(":
            child, idx = parse_tree_node(tokens, idx)
            children.append(child)
        else:
            children.append(tokens[idx])
            idx += 1

    if idx >= len(tokens):
        raise ValueError("Invalid tree: missing ')'")

    return {"label": label, "children": children}, idx + 1


def tree_string_to_node(tree_text: str) -> Any:
    tokens = tokenize_tree_string(tree_text)
    node, next_index = parse_tree_node(tokens, 0)
    if next_index != len(tokens):
        raise ValueError("Invalid tree: trailing tokens")
    return node


def build_corenlp_client(k_best=K_BEST, *, enable_parser_constraints=False,
                        enable_ner=False, enable_constituency_parse=False,
                        enable_dependency_parse=False, threads=DEFAULT_CORENLP_THREADS,
                        endpoint='http://localhost:9000', classpath=None,
                        timeout_ms=PARSER_TIMEOUT_MS, memory=CORENLP_MEMORY, start_server=None):
    """CoreNLP supplies only fixed tokens and POS; no lemma annotator."""
    if enable_ner or enable_constituency_parse or enable_dependency_parse or enable_parser_constraints:
        raise ValueError('This CoreNLP client is lexical only; use build_parser_client for CT/DA and the separate Stanza NER provider')
    # DD and MC workers read saved trees and never need Stanza or PyTorch.
    from stanza.server import CoreNLPClient, StartServer

    class _LoggedCoreNLPClient(CoreNLPClient):
        def stop(self):
            try:
                return super().stop()
            finally:
                log = getattr(self, '_kal2sf_server_log_stream', None)
                if log is not None:
                    log.close()

    properties_path = _write_corenlp_server_properties({})
    server_log_path = CORENLP_TMP_DIR / 'corenlp_server.log'
    stream = server_log_path.open('a', encoding='utf-8')
    options = {}
    if start_server is not None:
        options['start_server'] = StartServer.FORCE_START if start_server else StartServer.DONT_START
    try:
        client = _LoggedCoreNLPClient(annotators=['tokenize', 'ssplit', 'pos'],
            endpoint=endpoint, timeout=timeout_ms, memory=memory,
            properties=str(properties_path), classpath=classpath or _CONVERTER_CLASSPATH,
            threads=max(1, int(threads)), stdout=stream, stderr=stream, **options)
    except BaseException:
        stream.close()
        raise
    client._kal2sf_server_log_stream = stream
    client._kal2sf_server_log_path = server_log_path
    if client.start_cmd:
        if '-serverProperties' in client.start_cmd:
            client.start_cmd[client.start_cmd.index('-serverProperties') + 1] = str(properties_path.resolve())
        if '-quiet' in client.start_cmd:
            client.start_cmd[client.start_cmd.index('-quiet') + 1] = 'true'
        client.start_cmd.insert(1, f'-Djava.io.tmpdir={CORENLP_TMP_DIR.resolve()}')
    return client


def build_parser_client(k_best=K_BEST, *, enable_parser_constraints=False,
                        enable_ner=False, threads=DEFAULT_CORENLP_THREADS,
                        endpoint='http://localhost:9000', backend=None, supar_model=None,
                        classpath=None, timeout_ms=PARSER_TIMEOUT_MS, memory=CORENLP_MEMORY,
                        start_server=None):
    """Construct the shared Stanza DA parser for supervised or blind spans."""
    if (backend or STANZA_DA).strip().lower() != STANZA_DA or supar_model is not None:
        raise ValueError('Historical SuPar inputs cannot be used as Stanza DA syntax')
    if enable_ner:
        raise ValueError('NER is supplied separately by the Stanza NER provider')
    core = build_corenlp_client(threads=threads, endpoint=endpoint, classpath=classpath,
        timeout_ms=timeout_ms, memory=memory, start_server=start_server)
    return DirectDAParserClient(core, classpath=classpath or _CONVERTER_CLASSPATH)


def analyze_text(text, client=None, k_best=K_BEST, dict_loader=None, entities=None,
                 with_kb_ner=False, parser_constraints=None):
    """Return scored CT candidates and their own Basic/Enhanced graphs."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Expected a nonempty original utterance')
    if entities or with_kb_ner or dict_loader is not None:
        raise ValueError('Syntax takes raw text and explicit DA spans; no label or KB NER injection')
    if client is None:
        with build_parser_client(k_best=k_best) as owned:
            return analyze_text(text, client=owned, k_best=k_best, parser_constraints=parser_constraints)
    if getattr(client, '_kal2sf_parser_backend', None) != STANZA_DA:
        raise ValueError('Expected the current Stanza DA client')
    return client.analyze(text, k_best=k_best, parser_constraints=parser_constraints)

def stanza_da_resources():
    root = paths.STANZA_DA_DIR
    for name in ('ptb3-revised_electra-large.pt','electra/config.json',
                 'electra/pytorch_model.bin','aux/pretrain/conll17.pt','aux/forward_charlm/1billion.pt',
                 'aux/backward_charlm/1billion.pt'):
        if not (root/name).is_file():
            raise FileNotFoundError(f'Missing offline Stanza DA asset: {root/name}')
    return root

CORENLP_LEXICAL_ALIGNMENT = 'corenlp-native-tokens-utf16-v1'


def backend_identity(backend=None):
    if (backend or STANZA_DA) == STANZA_DA:
        return dict(backend=STANZA_DA, protocol='direct-native-score-span-portal-kbest-v3',
            model='en/' + DEPENDENCY_PACKAGES['depparse'], package_version=STANZA_VERSION, k=K_BEST,
            score='original_sentence_arc_scores_conditioned_on_span_portals',
            relation='original_sentence_best_legal_label_per_arc',
            phrase_pos='unconstrained_electra113_greedy_ptb_only',
            dependency_representation='stanza_basic_v1',
            lexical_alignment=CORENLP_LEXICAL_ALIGNMENT)
    if backend == CT_STANZA_DA:
        return dict(backend=CT_STANZA_DA, protocol='stanza-da-inorder-union64-greedy-beam32x12-v1',
            model='ptb3-revised_electra-large', package_version=STANZA_VERSION,
            lexical_alignment=CORENLP_LEXICAL_ALIGNMENT,
            score='sum_logprob_over_legal_actions_before_DA', seed='sha256_fixed_tokens_pos_v1')
    raise ValueError('Unknown parser identity')


class StanzaDAParserClient:
    """Own the blind PTB sidecar used alongside direct dependency parsing."""
    def __init__(self, core_client, *, classpath):
        self._core_client, self.classpath = core_client, classpath
        self._lock = threading.Lock()
        self._annotation_lock = threading.Lock()
        self._conversion_lock = threading.Lock()
        self._contexts = None
        self._last_text = self._last_annotation = None
        self._kal2sf_parser_backend = CT_STANZA_DA
        self._worker = None

    def __exit__(self, *exc):
        try:
            with self._conversion_lock:
                contexts, self._contexts = self._contexts, None
                if contexts is not None:
                    return contexts.__exit__(*exc)
        finally:
            self._close_model()

    def stop(self):
        if self._contexts is not None:
            self.__exit__(None, None, None)
        elif self._core_client is not None:
            self._core_client.stop()
        else:
            self._close_model()

    def __getattr__(self, name):
        return getattr(self._core_client, name)

    def _load(self):
        if self._worker is not None:
            return self._worker
        import json
        assets = stanza_da_resources()
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1')
        self._worker = subprocess.Popen([sys.executable, '-B', '-u',
            str(Path(__file__).resolve()), '--da-worker', str(assets)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8', env=env)
        ready = self._worker.stdout.readline()
        if not ready or json.loads(ready) != {'ready': True}:
            self._close_model()
            raise RuntimeError('Failed to load Stanza DA; see decoder stderr')
        return self._worker

    def _close_model(self):
        proc, self._worker = self._worker, None
        if proc is None:
            return
        try:
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        finally:
            proc.stdout.close()

    def parse_tagged(self, tagged, required=(), k=64):
        import json
        spans = validate_constraints(len(tagged), required)
        # Stable per input, independent of worker, split, gold or processing order.
        seed = int.from_bytes(hashlib.sha256(json.dumps(tagged, ensure_ascii=False,
            separators=(',', ':')).encode()).digest()[:8], 'big') & ((1<<63)-1)
        return self._decode_tagged(dict(tagged=tagged, req=spans, draws=k, seed=seed,
                                       width=32, keep=12 if k else 0))

    def scored_blind_constituents(self, tagged, k=CONSTITUENCY_TOP_K):
        """Unique unconstrained PTB hypotheses, with legal-transition log scores."""
        rows, _ = self._decode_tagged(dict(tagged=tagged, req=[], draws=0, seed=0,
                                           width=max(32, 2*k), keep=k))
        return [(tree_string_to_node(r['tree']), r['score']) for r in rows[:k]]

    def _decode_tagged(self, request):
        import json
        with self._lock:
            proc = self._load()
            proc.stdin.write(json.dumps(request, ensure_ascii=False)+'\n')
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError('Stanza DA decoder exited before returning a sentence')
            result = json.loads(line)
            if 'error' in result:
                raise ValueError(result['error'])
            scores,count = result['result']
            return [dict(tree=t,score=s) for t,s in scores], count


def direct_resources():
    path = paths.DEPENDENCY_DIR
    checkpoint = path / 'en/depparse' / (DEPENDENCY_PACKAGES['depparse'] + '.pt')
    if not checkpoint.is_file():
        raise RuntimeError(f'Missing dependency parser model: {checkpoint}. '
                           'Check DEPENDENCY_DIR in NLP_settings.py or run '
                           'python -B nlp_module/NLP_stanza_toolkit.py --download-models')
    return path


class DirectDAParserClient(StanzaDAParserClient):
    """Independent PTB sidecar for legacy phrase POS; the graph parser sees tokens only."""
    def __init__(self,core_client,*,classpath):
        super().__init__(core_client,classpath=classpath)
        self._kal2sf_parser_backend=STANZA_DA
        self._kal2sf_parser_constraints_enabled=True
        self._graph=self._snapshot=None
        self._ct_pool = None

    def __enter__(self):
        from concurrent.futures import ThreadPoolExecutor
        from learning_stage.parallelism import parallel_nlp
        if self._contexts is not None:raise RuntimeError('Dependency parser is already open')
        self._contexts=ExitStack()
        try:
            self._contexts.enter_context(self._core_client)
            if parallel_nlp(min_cpus=3):
                self._ct_pool = self._contexts.enter_context(ThreadPoolExecutor(1))
        except BaseException:
            self.__exit__(*sys.exc_info());raise
        return self

    def __exit__(self,*exc):
        self._ct_pool = None
        self._graph=self._snapshot=None
        return super().__exit__(*exc)

    def _graph_model(self):
        if self._graph is None:
            stanza = require_stanza()
            from stanza.models.common.vocab import VOCAB_PREFIX_SIZE
            root=direct_resources()
            with STANZA_INIT_LOCK:
                pipe=stanza.Pipeline('en',dir=str(root),package=None,
                    processors=dict(DEPENDENCY_PACKAGES),
                    tokenize_pretokenized=True, download_method=None, use_gpu=False, verbose=False)
            proc=pipe.processors['depparse']; model=proc.trainer.model
            if type(model).__name__!='GraphParser' or proc.trainer.args.get('reversed',False):
                raise RuntimeError('Expected forward Stanza graph parser')
            labels=proc.vocab['deprel'].unmap(list(range(VOCAB_PREFIX_SIZE,len(proc.vocab['deprel']))))
            self._graph=pipe,model,labels
        return self._graph

    def _score_tokens(self,tagged):
        import numpy as np
        import torch
        pipe,model,labels=self._graph_model()
        arc={}; tokens=[w for w,_ in tagged]
        layer=model.deprel_linear if model.args.get('use_arc_embedding') else model.deprel
        def get_arcs(_,args,val):arc['matrix']=val[1][0][0].copy()
        def get_labels(_,args,val):arc['rel']=val.squeeze(3)[0].detach().cpu().numpy().copy()
        with model.register_forward_hook(get_arcs),layer.register_forward_hook(get_labels),torch.inference_mode():
            words=pipe([tokens]).sentences[0].words
        if [w.text for w in words]!=tokens:raise ValueError('Direct dependency parser retokenized input')
        # Store best legal labels once per word pair, not a dense tensor per tree.
        root=labels.index('root')
        arc['rel'][:,:,root]=-np.inf
        relations=arc['rel'].argmax(2); relations[:,0]=root
        return arc['matrix'],relations,labels,[(w.upos,w.xpos) for w in words]

    def analyze(self,text,*,k_best,parser_constraints=None):
        with self._annotation_lock:
            if self._last_text!=text:
                self._last_annotation=aligned_lexical_records(text,self._core_client,True)
                self._last_text=text
            records=self._last_annotation
        return self.analyze_records(text,records,k_best=k_best,parser_constraints=parser_constraints)

    def analyze_records(self,text,records,*,k_best,parser_constraints=None):
        # One sentence per client at a time: scores/sidecar are shared by raw,
        # blind MWE and training Set hypotheses; mask/results are never shared.
        with self._conversion_lock:
            tokens=[r.as_dict() for r in records]
            if not tokens:raise ValueError('Direct DA needs nonempty canonical tokens')
            tagged=tuple((r['word'],r['pos']) for r in tokens)
            if self._snapshot is None or self._snapshot[0]!=tagged:
                # The dedicated CT process and the UD model only share input tokens.
                parse_ct = super().parse_tagged
                pending = self._ct_pool.submit(parse_ct, tagged, (), 0) if self._ct_pool else None
                matrix,rels,labels,tags=self._score_tokens(tagged)
                ct = pending.result() if pending is not None else parse_ct(tagged, (), 0)
                sidecar = ct[0][0]['tree']
                self._snapshot=tagged,matrix,rels,labels,tags,tree_string_to_node(sidecar)
            _,matrix,rels,labels,tags,node=self._snapshot
            starts={t['start_char']:i for i,t in enumerate(tokens)}
            ends={t['end_char']:i+1 for i,t in enumerate(tokens)}
            required=[]
            for c in parser_constraints or ():
                if c.get('label_pattern','.*')!='.*' or c['start'] not in starts or c['end'] not in ends:
                    raise ValueError('Direct DA needs complete canonical token boundaries')
                required.append((starts[c['start']],ends[c['end']]))
            required=validate_constraints(len(tokens),required)
            candidates=direct_kbest(matrix,required,k_best)
            head_rows = [heads for _, heads in candidates]
            deps = basic_native(head_rows, rels, labels)
            trees = []
            for i, ((score, _), dep) in enumerate(zip(candidates, deps), 1):
                basic=dependency_edges(dep)
                trees.append(dict(index=i,node=node,parse_score=score,dep_edges=basic,syntax_source='direct_ud'))
            return dict(text=text,parser_backend=STANZA_DA,parser_identity=backend_identity(),
                direct_dependencies=deps,parser_constraint_info=dict(requested=len(parser_constraints or ()),
                    token_spans=required,fallback_used=False,transport='stanza_direct_dependency_portals'),
                sentences=[dict(index=1,tokens=[r['word'] for r in tokens],token_data=tokens,
                    token_space='corenlp',pos=list(tagged),trees=trees,dep_edges=trees[0]['dep_edges'],
                    dependency='direct Stanza basic',
                    kbest_info=dict(raw_kbest_count=len(trees),unique_tree_count=len(trees),
                        requested_k_best=k_best,fallback_used=False,parser_backend=STANZA_DA))])


def constituency_tokens(node: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(row['word'] for row in leaf_records(node))


# Canonical CoreNLP token coordinates (shared by Learning and Reasoning).
TOKEN_SPACE = "corenlp"


@dataclass(frozen=True)
class TokenRecord:
    """Stable identity and linguistic observations for one parser token."""

    index: int
    surface: str
    pos: str
    start_char: int
    end_char: int

    @property
    def text(self) -> str:
        return self.surface

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            # Existing consumers use either ``word`` or ``text``.
            "word": self.surface,
            "text": self.surface,
        }


def _surface(token: Any) -> str:
    return str(
        getattr(token, "word", "")
        or getattr(token, "originalText", "")
        or ""
    )


def records_from_corenlp_tokens(
    tokens: Sequence[Any],
    *,
    include_linguistic_features: bool,
    source_text: str | None = None,
) -> list[TokenRecord]:
    """Convert CoreNLP protobuf tokens into the project-wide representation."""
    coordinates = None
    if source_text is not None and any(ord(char)>0xFFFF for char in source_text):
        coordinates, units = {0:0}, 0
        for index, char in enumerate(source_text,1):
            units += 2 if ord(char)>0xFFFF else 1
            coordinates[units]=index
    records: list[TokenRecord] = []
    for index, token in enumerate(tokens):
        surface = _surface(token)
        pos = (
            str(getattr(token, "pos", "") or "")
            if include_linguistic_features
            else ""
        )
        lo,hi=int(getattr(token,'beginChar',0)),int(getattr(token,'endChar',0))
        if coordinates is not None:
            if lo not in coordinates or hi not in coordinates:
                raise ValueError('CoreNLP UTF-16 token boundary is not a Unicode code-point boundary')
            lo,hi=coordinates[lo],coordinates[hi]
        records.append(TokenRecord(
            index=index,
            surface=surface,
            pos=pos,
            start_char=lo,
            end_char=hi,
        ))
    return records


def aligned_lexical_records(text, client, include_linguistic_features=True):
    """Use CoreNLP's own token boundaries and POS; convert UTF-16 offsets only."""
    annotators='tokenize,ssplit,pos' if include_linguistic_features else 'tokenize,ssplit'
    annotation=client.annotate(text,properties={'annotators':annotators,'ssplit.isOneSentence':'true'})
    sentences=list(getattr(annotation,'sentence',[]))
    if not sentences:return []
    if len(sentences)!=1:raise ValueError('KAL2SF utterance must map to exactly one CoreNLP sentence')
    return records_from_corenlp_tokens(list(sentences[0].token),
        include_linguistic_features=include_linguistic_features,source_text=text)


def _lexical_row(index, surface, pos, start=-1, end=-1):
    word = str(surface)
    return dict(index=int(index), surface=word, word=word, text=word,
                pos=str(pos or ""), start_char=int(start), end_char=int(end))


def _legacy_token(index, item):
    if isinstance(item, Mapping):
        fields = {k: v for k, v in item.items() if k != 'lemma'}
        surface = fields.get('surface', fields.get('word', fields.get('text', '')))
        fields.update(_lexical_row(fields.get('index', index), surface,
                                   fields.get('pos', fields.get('xpos', '')),
                                   fields.get('start_char', -1), fields.get('end_char', -1)))
        return fields
    values = item if isinstance(item, (list, tuple)) else (item,)
    return _lexical_row(index, values[0] if values else '', values[2] if len(values) > 2 else '')


def token_records(payload: Mapping[str, Any] | Sequence[Any]) -> list[dict[str, Any]]:
    """Read canonical rows; upgrade legacy token sequences or parallel columns.

    A legacy token without coordinates gets -1, never an invented source offset.
    Canonical rows retain their original fields, except the retired lemma.
    """
    if not isinstance(payload, Mapping):
        return [_legacy_token(i, item) for i, item in enumerate(payload)]

    rows = payload.get("token_records", [])
    if isinstance(rows, list) and rows:
        return [{k: v for k, v in row.items() if k != 'lemma'}
                for row in rows if isinstance(row, Mapping)]

    surfaces = list(payload.get("tokens", []))
    tags = list(payload.get("pos_tokens", []))
    spans = list(payload.get("token_spans", []))
    result = []
    for i, surface in enumerate(surfaces):
        span = spans[i] if i < len(spans) else ()
        start, end = (span[0], span[1]) if isinstance(span, Sequence) and len(span) >= 2 else (-1, -1)
        result.append(_lexical_row(i, surface, tags[i] if i < len(tags) else '', start, end))
    return result


def indices_overlapping_char_span(
    records: Sequence[Mapping[str, Any]],
    start_char: int,
    end_char: int,
) -> list[int]:
    """Return canonical token indices overlapping a dataset character span."""
    if start_char < 0 or end_char <= start_char:
        return []
    return [
        int(row.get("index", index))
        for index, row in enumerate(records)
        if int(row.get("start_char", -1)) < end_char
        and int(row.get("end_char", -1)) > start_char
    ]


# Raw syntax envelopes, validation and per-tree POS details.
SYNTAX_PROTOCOL = 'blind-exam-syntax-v2-no-lemma'
# Read-only compatibility for the previously generated SNIPS details. Fresh
# parser output keeps SYNTAX_PROTOCOL; never relabel cached trees or hashes.
CACHED_ALPHA_PERIOD_PROTOCOL = 'blind-exam-syntax-v3-no-lemma-blind-alpha-periods'
POS_EXTRACTION_PROTOCOL = 'constituent-strict-lca-v1'


@dataclass(frozen=True)
class ParserConfig:
    classpath: str
    endpoint: str = 'http://localhost:9000'
    k_best: int = K_BEST
    timeout_ms: int = PARSER_TIMEOUT_MS
    memory: str = CORENLP_MEMORY
    start_server: bool = False
    include_enhanced: bool = False
    backend: str = STANZA_DA

    def __post_init__(self):
        if not self.classpath or type(self.k_best) is not int or self.k_best != K_BEST:
            raise ValueError(f'ParserConfig requires direct dependency Top-{K_BEST}; rebuild legacy tree inputs')
        if type(self.timeout_ms) is not int or self.timeout_ms < 1:
            raise ValueError('Positive parser timeout required')
        if self.include_enhanced is not False:
            raise ValueError('The formal parser uses Basic UD only')
        if self.backend != STANZA_DA:
            raise ValueError('Unknown formal dependency backend')
        host = urlparse(self.endpoint).hostname
        if self.start_server and host != 'localhost':
            raise ValueError('Stanza-owned CoreNLP servers require endpoint host localhost')


def clean_node(node):
    """Remove sentence-level NER/dependency metadata, retaining candidate POS."""
    return dict(label=node['label'], children=[clean_node(c) if isinstance(c, dict)
                else c for c in node.get('children', [])])


def syntax_token_records(text, tree):
    return [dict(index=i, word=text[lo:hi], text=text[lo:hi],
                 pos=tree['pos'][i], start_char=lo, end_char=hi)
            for i, (lo, hi) in enumerate(tree['spans'])]


class RawParser:
    """Direct Stanza dependency parser with explicit CoreNLP server ownership.

    Connecting to an existing endpoint never starts/stops that server. Starting
    a new server is opt-in; Stanza refuses an occupied port in FORCE_START mode.
    ``parse`` is the shared unlabelled initial parse. ``parse_constrained`` is
    explicit blind MWE augmentation; HSA Set filtering remains Training-only.
    Neither entry consults NER, LLM, gold or a knowledge base.
    """
    def __init__(self, config, *, shared_server=False):
        self.config = config
        self.shared_server = shared_server
        self.client = None

    @property
    def backend_sha256(self):
        from knowledge_base.Services_read import digest
        from nlp_module.BIO_tagging_DA import ADAPTIVE_TREE_PROTOCOL
        identity = backend_identity(self.config.backend)
        return digest(dict(adapter='kal2-direct-ud-da-v1', adaptive_policy=ADAPTIVE_TREE_PROTOCOL,
                           identity=identity, **asdict(self.config)))

    def __enter__(self):
        c = self.config
        self.client = build_parser_client(endpoint=c.endpoint, classpath=c.classpath,
            start_server=c.start_server and not self.shared_server, backend=c.backend,
            enable_ner=False, enable_parser_constraints=True,
            k_best=c.k_best, timeout_ms=c.timeout_ms, memory=c.memory, threads=DEFAULT_CORENLP_THREADS)
        try:
            self.client.__enter__()
        except BaseException:
            self.client.stop()
            self.client = None
            raise
        return self

    def __exit__(self, *exc):
        if self.client is not None:
            self.client.__exit__(*exc)
            self.client = None

    def boundary_constituents(self, text, seed_tree):
        """Blind PTB details on native token offsets, even for a cached UD seed."""
        client = self.client
        if isinstance(client, DirectDAParserClient):
            with client._annotation_lock:
                records = (client._last_annotation if client._last_text == text
                           else aligned_lexical_records(text, client._core_client, True))
            spans = [(r.start_char, r.end_char) for r in records]
            tags = ([r.pos for r in records] if spans != list(map(tuple, seed_tree['spans']))
                    else seed_tree['pos'])
        else:
            spans, tags = seed_tree['spans'], seed_tree['pos']
        tagged = [(text[a:b], tag) for (a,b), tag in zip(spans,tags,strict=True)]
        from nlp_module.constituency_tree import blind_ptb_candidates
        return spans, blind_ptb_candidates(tagged, self)

    def parse_constrained(self, text, constraints):
        """Explicit blind MWE DA, never called from a rule/MC matching loop."""
        if self.client is None:
            raise RuntimeError('Use RawParser as a context manager')
        from nlp_module.BIO_tagging_DA import analyze_with_adaptive_tree_generation, DEFAULT_MAX_K_BEST
        from knowledge_base.Services_read import digest
        analysis = analyze_with_adaptive_tree_generation(text, filter_sentence=text,
            hsa_sets=[], client=self.client, initial_k_best=self.config.k_best,
            max_k_best=max(self.config.k_best,DEFAULT_MAX_K_BEST),
            parser_constraints=constraints, mwe_constraints=constraints)
        generation = dict(constraints=constraints,
            parser_constraint_info=analysis.get('parser_constraint_info',{}),
            adaptive=analysis['adaptive_tree_generation_info'])
        return materialize_sentence_syntax(text, analysis, classpath=self.config.classpath,
            backend_sha256=digest([self.backend_sha256, constraints]),
            diagnostics=dict(gold_annotations_used=False, training_filters_applied=False,
                parser_backend=self.config.backend, parser_identity=analysis.get('parser_identity'),
                adaptive_tree_generation_info=analysis['adaptive_tree_generation_info'],
                mwe_constraint_generation=generation))

    def parse(self, text):
        if self.client is None:
            raise RuntimeError('Use RawParser as a context manager')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Expected nonempty raw sentence text only')
        from nlp_module.BIO_tagging_DA import analyze_with_adaptive_tree_generation
        result = analyze_with_adaptive_tree_generation(text, filter_sentence=text,
            hsa_sets=[], client=self.client, initial_k_best=self.config.k_best,
            parser_constraints=None, mwe_constraints=[])
        return materialize_sentence_syntax(text, result, classpath=self.config.classpath,
            backend_sha256=self.backend_sha256,
            diagnostics=dict(requested_k=self.config.k_best,
                adaptive_tree_generation_info=result['adaptive_tree_generation_info'],
                parser_backend=self.config.backend, parser_identity=result.get('parser_identity'),
                gold_annotations_used=False, training_filters_applied=False,
                candidate_policy='all_returned_candidates', pos_policy='each_candidate_own_pos',
                lexical_policy='CoreNLP_tokens_POS_without_lemma'))


def materialize_sentence_syntax(text, analysis, *, classpath, backend_sha256, diagnostics):
    """Pair each Basic UD analysis with its original PTB sidecar and native score."""
    from knowledge_base.Services_read import digest
    from reasoning_stage.Dependency_Conversion import blind_question
    if len(analysis.get('sentences', [])) != 1:
        raise ValueError('Exactly one sentence per parse is required')
    sentence = analysis['sentences'][0]
    tokens, entries = sentence['token_data'], sentence['trees']
    nodes = [clean_node(e['node']) for e in entries]
    if analysis.get('parser_backend') != STANZA_DA or 'direct_dependencies' not in analysis:
        raise ValueError('Direct dependency analysis is missing; a phrase-POS sidecar is not a dependency source')
    dependencies = analysis['direct_dependencies']
    if len(dependencies) != len(entries):
        raise ValueError('Dependency conversion dropped candidate trees')
    trees = []
    for entry, node, dep in zip(entries, nodes, dependencies):
        leaves = leaf_records(node)
        if len(tokens) != len(leaves):
            raise ValueError('Candidate token alignment differs from parser coordinates')
        trees.append(dict(tree_id=entry['index'], node=node,
            pos=[leaf['pos'] for leaf in leaves],
            spans=[[t['start_char'], t['end_char']] for t in tokens],
            edges=[list(e) for e in dependency_edges(dep)], parse_score=entry.get('parse_score')))
        trees[-1]['syntax_source'] = 'direct_ud'
        trees[-1]['basic_deprels'] = list(dep['deprels'])
    question = blind_question(dict(text=text))
    envelope = dict(protocol=SYNTAX_PROTOCOL, question_sha256=digest(question),
        backend_sha256=backend_sha256, trees=trees,
        diagnostics=dict(diagnostics, returned_trees=len(trees),
                         dependency_representation='basic'))
    return validate_sentence_syntax(text, envelope)


def validate_sentence_syntax(text, syntax):
    # Do not let pre-applied semantic atoms, NER or gold metadata enter a blind
    # conversion through nested nodes even when the outer tree fields look safe.
    from reasoning_stage.Dependency_Conversion import blind_question
    def validate_node(node):
        if not isinstance(node, dict) or set(node) != {'label', 'children'}:
            raise ValueError('Syntax nodes accept label/children only, not annotation metadata')
        for child in node['children']:
            if isinstance(child, dict):
                validate_node(child)
            elif not isinstance(child, str):
                raise ValueError('Invalid syntax leaf')
    for tree in syntax['trees']:
        validate_node(tree['node'])
    return validate_syntax(blind_question(dict(text=text)), syntax, syntax['backend_sha256'])


def validate_question(question):
    from reasoning_stage.Dependency_Conversion import blind_question
    if set(question) != {'text', 'question_key'} or question != blind_question(question):
        raise ValueError('Raw parser accepts text/hash only, not references or training ids')


def validate_syntax(question, syntax, backend_sha256):
    from knowledge_base.Services_read import digest
    from reasoning_stage.Dependency_Conversion import checked_span
    validate_question(question)
    cached_alpha_periods = syntax.get('protocol') == CACHED_ALPHA_PERIOD_PROTOCOL
    if cached_alpha_periods:
        identity = syntax.get('diagnostics', {}).get('parser_identity', {})
        expected = dict(backend_identity(identity.get('backend')), lexical_alignment='blind-alpha-period-split-retag-utf16-v1')
        if identity != expected:
            raise ValueError('SNIPS cached syntax lacks the verified alpha-period parser identity')
    if (set(syntax) != {'protocol','question_sha256','backend_sha256','trees','diagnostics'} or
            (syntax['protocol'] != SYNTAX_PROTOCOL and not cached_alpha_periods) or syntax['question_sha256'] != digest(question) or
            syntax['backend_sha256'] != backend_sha256):
        raise ValueError('Not a fresh blind parse from the selected backend')
    ids = set()
    for tree in syntax['trees']:
        required = {'tree_id','node','pos','spans','edges','parse_score'}
        if set(tree) - {'mwe_da','syntax_source','basic_deprels'} != required:
            raise ValueError('Unexpected syntax fields, legacy caches are not accepted')
        if 'syntax_source' in tree and (tree['syntax_source']!='direct_ud' or
                syntax['diagnostics'].get('parser_identity',{}).get('backend')!=STANZA_DA):
            raise ValueError('Mismatched dependency tree source')
        if 'mwe_da' in tree:
            from nlp_module.BIO_tagging_DA import tree_rows
            tree_rows(question['text'],tree,tree['mwe_da'].get('vocabulary',[]))
        tid = tree['tree_id']; n = len(tree['spans'])
        if type(tid) is not int or tid < 1 or tid in ids or not n:
            raise ValueError('Invalid tree identity')
        ids.add(tid)
        leaves = leaf_records(tree['node'])
        if len(leaves) != n or len(tree['pos']) != n:
            raise ValueError('Incomplete tree token alignment')
        if tree['pos'] != [x['pos'] for x in leaves]:
            raise ValueError('POS must be from this candidate tree')
        if any(not isinstance(pos, str) or not pos or pos == '?' for pos in tree['pos']):
            raise ValueError('Missing POS')
        escapes = {'-LRB-':'(', '-RRB-':')', '-LSB-':'[', '-RSB-':']', '-LCB-':'{', '-RCB-':'}',
                   '``':'"', "''":'"'}
        # CoreNLP LexerUtils.normalizeFractions: native leaf spelling may be
        # expanded while beginChar/endChar still refer to one original glyph.
        # Validate only these tokenizer spellings, never rewrite spans/trees
        # or apply numerical equality (e.g. 0.5 is not an alias for 1/2).
        fractions = {'¼':'1/4', '½':'1/2', '¾':'3/4', '⅓':'1/3', '⅔':'2/3'}
        for token_index, (span, leaf) in enumerate(zip(tree['spans'], leaves)):
            lo, hi = checked_span(span, question['text'])
            surface = normal(question['text'][lo:hi])
            word = normal(escapes.get(leaf['word'], leaf['word']))
            # In archived SNIPS CTs CoreNLP may retain an abbreviation's dot
            # in the preceding leaf AND emit it as the next token. Require
            # that exact adjacent source dot; do not loosen arbitrary spans.
            duplicate_period = (cached_alpha_periods and word == surface + '.'
                and token_index + 1 < len(leaves)
                and list(tree['spans'][token_index + 1]) == [hi, hi + 1]
                and question['text'][hi:hi + 1] == '.'
                and leaves[token_index + 1]['word'] == '.')
            if surface != word and fractions.get(surface) != word and not duplicate_period:
                raise ValueError('Tree leaves and exact text coordinates differ')
        if any(a[1] > b[0] for a,b in zip(tree['spans'],tree['spans'][1:])):
            raise ValueError('Overlapping token spans')
        # A DT is a rooted tree, not a union of several candidates.
        parents = {}
        for edge in tree['edges']:
            if (not isinstance(edge,list) or len(edge)!=2 or any(type(i)is not int or not 0<=i<n for i in edge)
                    or edge[0] == edge[1] or edge[1] in parents):
                raise ValueError('Invalid candidate dependency tree')
            parents[edge[1]] = edge[0]
        if len(parents) != n-1:
            raise ValueError('Incomplete candidate dependency tree')
        if tree.get('syntax_source')=='direct_ud' or 'basic_deprels' in tree:
            rels=tree.get('basic_deprels',())
            if (len(rels)!=n or any(not isinstance(r,str)
                    or not r or (r=='root')!=(i not in parents) for i,r in enumerate(rels))):
                raise ValueError('Direct dependency labels must match their native basic heads')
        for i in range(n):
            visited = set()
            while i in parents:
                if i in visited: raise ValueError('Dependency cycle')
                visited.add(i); i = parents[i]
    return syntax


def leaf_records(node):
    """Only syntax labels and lexical leaves survive this traversal."""
    leaves = []
    def walk(n, ancestors, path=()):
        if not isinstance(n, dict) or not isinstance(n.get('label'), str):
            raise ValueError('Malformed constituency node')
        children = n.get('children')
        if not isinstance(children, list) or not children:
            raise ValueError('Empty constituency node')
        if len(children) == 1 and isinstance(children[0], str):
            leaves.append(dict(idx=len(leaves), word=children[0], pos=n['label'],
                parent_label=ancestors[-1] if ancestors else '',
                grandparent_label=ancestors[-2] if len(ancestors) > 1 else '',
                node_path=path, ancestor_labels=(*ancestors, n['label'])))
        else:
            for index, child in enumerate(children):
                walk(child, [*ancestors, n['label']], (*path, index))
    walk(node, [])
    return leaves


def span_pos_data(leaves, indices):
    """One tree's strict LCA, identified by node paths rather than labels.

    Single tokens use the preterminal POS; multi-token spans may have any
    constituency category. Preserve extra leaves dominated by the LCA for
    auditing instead of pretending the node covers only the selected words.
    """
    ids = list(indices)
    empty = dict(protocol=POS_EXTRACTION_PROTOCOL, pos='?', selected_indices=ids,
                 node_path=None, covered_indices=[], extra_indices=[])
    if not ids or any(type(i) is not int or not 0 <= i < len(leaves) for i in ids):
        return empty
    ids = sorted(set(ids))
    infos = [leaves[i] for i in ids]
    if any('node_path' not in info or 'ancestor_labels' not in info for info in infos):
        raise ValueError('Strict span POS requires actual constituent node paths')
    common = list(infos[0]['node_path'])
    for info in infos[1:]:
        path = info['node_path']
        common = common[:next((j for j, (a, b) in enumerate(zip(common, path))
                              if a != b), min(len(common), len(path)))]
    covered = [info['idx'] for info in leaves
               if tuple(info['node_path'][:len(common)]) == tuple(common)]
    return dict(protocol=POS_EXTRACTION_PROTOCOL,
                pos=infos[0]['ancestor_labels'][len(common)] or '?',
                selected_indices=ids, node_path=common, covered_indices=covered,
                extra_indices=sorted(set(covered) - set(ids)))


def span_pos(tree, ids):
    from rule_set_optimization.remove_hallucination_rules import static_value
    node, ids = tree['node'], tuple(ids)
    if any(type(i) is not int for i in ids):
        return span_pos_data(leaf_records(node), ids)['pos']
    return static_value('span_pos', (node,), ids, lambda: span_pos_data(
        static_value('pos_leaves', (node,), (), lambda: leaf_records(node)), ids)['pos'])
