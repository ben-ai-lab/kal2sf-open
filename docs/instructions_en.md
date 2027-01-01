# KAL2SF

<a id="installation"></a>

## Model Download

See [Environment Setup and Model Download](installation_en.md) for details.

## Data Preparation

### 1. Download the SNIPS GetWeather task

Repository: [sonos/nlu-benchmark · 2017-06-custom-intent-engines/GetWeather/](https://github.com/sonos/nlu-benchmark/tree/master/2017-06-custom-intent-engines/GetWeather)

- Download: `train_GetWeather_full.json`\
  Save to: `datasets/snips_experiment/GetWeather_original/train_GetWeather_full.json`

- Download: `validate_GetWeather.json`\
  Save to: `datasets/snips_experiment/GetWeather_original/validate_GetWeather.json`

### 2. Convert the format

Format conversion with [convert_snips.py](../datasets/getweather_denoise_toolkit/convert_snips.py)

```bash
python datasets/getweather_denoise_toolkit/convert_snips.py
```

### 3. Denoise

Denoising script [denoise_snips.py](../datasets/getweather_denoise_toolkit/denoise_snips.py)

```bash
python datasets/getweather_denoise_toolkit/denoise_snips.py
```

## Three sets of experiments

### Experiment 1: denoised training set → original validation set

```bash
python -B demo_experiments/run_learning.py --denoised-data
python -B demo_experiments/run_reasoning.py --original-data
```

**Experiment outputs:**

- Service Rules: `tmp/output/GetWeather/learning/services.txt`
- Requests and matching Service Rules : `tmp/output/GetWeather/reasoning_original/requests.txt`

### Experiment 2: denoised training set → denoised validation set

```bash
python -B demo_experiments/run_learning.py --denoised-data
python -B demo_experiments/run_reasoning.py --denoised-data
```

**Experiment outputs:**

- Service Rules: `tmp/output/GetWeather/learning/services.txt`
- Requests and matching Service Rules: `tmp/output/GetWeather/reasoning/requests.txt`

### Experiment 3: denoised training set + [6 supplemental examples](../datasets/snips_experiment/GetWeather_supplemental_data/train_GetWeather_supplemental.json) → denoised validation set

```bash
python -B demo_experiments/run_learning.py --supplementing-data
python -B demo_experiments/run_reasoning.py --supplementing-data
```

**Experiment outputs:**

- Service Rules: `tmp/output/GetWeather/learning_supplementing/services.txt`
- Requests and matching Service Rules: `tmp/output/GetWeather/reasoning_supplementing/requests.txt`
