"""两个入口共用 tmp/output/<Task>/learning 和 tmp/output/<Task>/reasoning。"""
from pathlib import Path

# GetWeather ROC is label-based; shared vocabularies are keyed by task.
KB_DIR = Path(__file__).resolve().parent / 'snips' / 'GetWeather'
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / 'tmp' / 'output'
