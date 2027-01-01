"""Reasoning: 所有任务共用整句 NER 候选筛选参数。"""

NER_TOP_K = 6
NER_SCORE_DIFF_THRESHOLD = 5.5  # 第一名与当前候选的分差上限，含等号。
