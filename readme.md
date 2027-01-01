## KAL2SF algorithm
* resolve scaling laws and eliminate hallucinations by approaching human-like learning
* explainable to humans
* demonstrated by slot-filling task of natural language understanding
* strongly suggested to read our preprint ***Leveraging Knowledge and Logic to Resolve Scaling Laws and Eliminate Hallucinations*** before moving on, downloadable from preprints.org [here](https://www.preprints.org/manuscript/202612.3613/) or an updated version on Github [here](kal2_preprint.pdf) or the latest version on our offical website [here](http://benai.com.cn/wp-content/uploads/kal2_preprint.pdf), the preprint is not peer-reviewed but worth reading

### main features 
#### scaling laws resolved

|  |   |
| --- | --- |
| dataset | denoised SNIPS |
| model size | ours: pico, ~hundreds <br>pre-trained NLP Models: ~0.5B |
| labelled dataset size | ours: pico, ~thousands <br>pre-trained NLP models: ~40B token |
| GPU              | not required                                |
| CPU                 |  32 vCPU AMD EPYC 9654                                          |
| task                  | GetWeather, ~2000 utterances                                          |
| Learning Time       | ~15 min, varies depending on paralledled threads                                  |
| Memory Usage              | ~7GB, varies depending on paralleled threads                                          |

#### hallucinations eliminiated

| GetWeather task | precision | accuracy | recall | hallucinations |
| -- | -- | -- |  --- | -- |
|  original validation dataset   | 87%  | 63%    | 80% | data noise must be removed              |
| denoised validation dataset | 98% | 94% | 98% | eliminiated, OOC not hallucinations|
| data supplemented to training dataset    | 100% | 100% | 100% | eliminiated|

#### white-box explainability achieved

| Component | Example |
| --- | --- |
| **Input** | Will it rain in Atlas? |
| **Request** | *x* = "Atlas" ∧ *x*.BIO = [16, 21] ∧ *x* ∈ NerCat[GPE] ∧ hasDep(*x*, "in") |
| **Service Rule** | ∀*x*, *x* ∈ NerCat[GPE] ∧ hasDep(*x*, "in") ⇒ fill_slot(slot[city], *x*) |
| **Slot** | city |

#### limitations
* only process de-noised dataset
* only *GetWeather* task of SNIPS dataset

#### to cite our work
```
@misc{huang2026kal2,
  author = {Huang, Chenxi and Zhuang, Xinyu},
  title = {Leveraging Knowledge and Logic to Resolve Scaling Laws and Eliminate Hallucinations},
  howpublished = {Preprint},
  year = {2026},
  month = {dec},
  doi = {10.20944/preprints202612.3613.v1},
  url = {https://www.preprints.org/manuscript/202612.3613/v1},
  note = {Version 1, not peer-reviewed}
}
```

## English
* [instructions](docs/instructions_en.md)

## 中文
* [instructions](docs/instructions_cn.md)

## BenAI Lab
* [homepage on GitHub](https://ben-ai-lab.github.io)
* [official website](http://benai.com.cn/en/benai-lab/)
