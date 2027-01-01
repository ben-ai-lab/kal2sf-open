# KAL2SF

<a id="安装"></a>

## 模型下载

详见[准备环境与模型下载](installation_cn.md)。

## 数据准备

### 1. 下载 SNIPS，GetWeather task

仓库：[sonos/nlu-benchmark · 2017-06-custom-intent-engines/GetWeather/](https://github.com/sonos/nlu-benchmark/tree/master/2017-06-custom-intent-engines/GetWeather)

- 下载：`train_GetWeather_full.json`\
  保存到：`datasets/snips_experiment/GetWeather_original/train_GetWeather_full.json`

- 下载：`validate_GetWeather.json`\
  保存到：`datasets/snips_experiment/GetWeather_original/validate_GetWeather.json`

### 2. 转换格式

[convert_snips.py](../datasets/getweather_denoise_toolkit/convert_snips.py) 格式转换

```bash
python datasets/getweather_denoise_toolkit/convert_snips.py
```

### 3. 去噪

[denoise_snips.py](../datasets/getweather_denoise_toolkit/denoise_snips.py) 去噪脚本

```bash
python datasets/getweather_denoise_toolkit/denoise_snips.py
```

## 三组实验

### 实验一：去噪训练集 → 原始验证集

```bash
python -B demo_experiments/run_learning.py --denoised-data
python -B demo_experiments/run_reasoning.py --original-data
```

### 实验二：去噪训练集 → 去噪验证集

```bash
python -B demo_experiments/run_learning.py --denoised-data
python -B demo_experiments/run_reasoning.py --denoised-data
```

### 实验三：去噪训练集 + [6 条补充样本](../datasets/snips_experiment/GetWeather_supplemental_data/train_GetWeather_supplemental.json) → 去噪验证集

```bash
python -B demo_experiments/run_learning.py --supplementing-data
python -B demo_experiments/run_reasoning.py --supplementing-data
```
