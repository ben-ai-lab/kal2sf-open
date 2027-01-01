"""模型下载、Learning 和 Reasoning 共用的本地资源与解析参数。"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / 'large_files'
STANZA_NLP_CACHE = PROJECT_ROOT / 'tmp/stanza_nlp_module_cache'
NER_DIR = MODEL_ROOT / 'stanza_resources'
DEPENDENCY_DIR = MODEL_ROOT / 'stanza_dependency'
STANZA_DA_DIR = MODEL_ROOT / 'stanza_da'  # 成分树和 NER 共用的 ELECTRA 也在此目录
CORENLP_DIR = MODEL_ROOT / 'stanford-corenlp'

DEPENDENCY_TOP_K = 5
CONSTITUENCY_TOP_K = 5
NER_MODEL = 'ontonotes_electra-large'
DEPENDENCY_PACKAGES = dict(tokenize='combined', pos='combined_charlm',
                           lemma='combined_nocharlm', depparse='combined_charlm')

CORENLP_MEMORY = '1G'
CORENLP_THREADS = 1  # 每个 CoreNLP 服务的线程数
PARSER_TIMEOUT_MS = 120_000
TORCH_THREADS = 1  # Learning 准备 NLP 数据时单个 PyTorch 运算的 CPU 线程数。
CT_THREADS = 2  # 独立 CT 解析进程的 CPU 线程数。
