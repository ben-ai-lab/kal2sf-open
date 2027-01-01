"""Learning: NER、Dependency Discovery 与并行处理。"""
from fractions import Fraction

NER_TOP_K = 5
NER_SCORE_DIFF_THRESHOLD = 2.0  # 生成 S 时，仅限制与标注不相交的 NE。
MIN_RULE_CONFIDENCE = Fraction("0.04")  # Cat 规则展开前的最低置信度，含等号。

WORKERS = None  # 自动选择 DD 和 Model Checking 的进程数；正整数表示手动指定。
PARALLEL_NLP_PREPARATION = True  # Learning 和 Reasoning 按可用资源并行准备 NER、CT 和 DT。
