# 准备环境与模型下载

## 1. 运行环境

- python 推荐使用 [Python 3.10](https://www.python.org/downloads/) 
- java 推荐 [JDK 11](https://adoptium.net/temurin/releases/?version=11)
- 安装依赖：

```bash
python -m pip install -r requirements.txt
```

## 2. 模型下载

### 2.1 自动下载（推荐）

直接运行[NLP_stanza_toolkit.py](../nlp_module/NLP_stanza_toolkit.py) 即可

```bash
python -B nlp_module/NLP_stanza_toolkit.py --download-models
```

### 2.2 手动下载（备用方案）

#### 2.2.1 Stanza Resources File

仓库：[stanfordnlp/stanza-resources](https://github.com/stanfordnlp/stanza-resources)

- 下载：`resources_1.12.0.json`\
  分别保存到：`large_files/stanza_resources/resources.json`、`large_files/stanza_dependency/resources.json`（各一份）

#### 2.2.2 Named Entity Recognition

仓库：[stanfordnlp/stanza-en · v1.12.0](https://huggingface.co/stanfordnlp/stanza-en/tree/v1.12.0)

- 下载：`models/tokenize/combined.pt`\
  保存到：`large_files/stanza_resources/en/tokenize/combined.pt`

- 下载：`models/mwt/combined.pt`\
  保存到：`large_files/stanza_resources/en/mwt/combined.pt`

- 下载：`models/forward_charlm/1billion.pt`\
  保存到：`large_files/stanza_resources/en/forward_charlm/1billion.pt`

- 下载：`models/backward_charlm/1billion.pt`\
  保存到：`large_files/stanza_resources/en/backward_charlm/1billion.pt`

- 下载：`models/ner/ontonotes_electra-large.pt`\
  保存到：`large_files/stanza_resources/en/ner/ontonotes_electra-large.pt`

- 下载：`models/pretrain/fasttextcrawl.pt`\
  保存到：`large_files/stanza_resources/en/pretrain/fasttextcrawl.pt`

#### 2.2.3 Universal Dependency 

仓库：[stanfordnlp/stanza-en · v1.12.0](https://huggingface.co/stanfordnlp/stanza-en/tree/v1.12.0)

- 下载：`models/tokenize/combined.pt`\
  保存到：`large_files/stanza_dependency/en/tokenize/combined.pt`

- 下载：`models/mwt/combined.pt`\
  保存到：`large_files/stanza_dependency/en/mwt/combined.pt`

- 下载：`models/forward_charlm/1billion.pt`\
  保存到：`large_files/stanza_dependency/en/forward_charlm/1billion.pt`

- 下载：`models/backward_charlm/1billion.pt`\
  保存到：`large_files/stanza_dependency/en/backward_charlm/1billion.pt`

- 下载：`models/pos/combined_charlm.pt`\
  保存到：`large_files/stanza_dependency/en/pos/combined_charlm.pt`

- 下载：`models/lemma/combined_nocharlm.pt`\
  保存到：`large_files/stanza_dependency/en/lemma/combined_nocharlm.pt`

- 下载：`models/depparse/combined_charlm.pt`\
  保存到：`large_files/stanza_dependency/en/depparse/combined_charlm.pt`

- 下载：`models/pretrain/conll17.pt`\
  保存到：`large_files/stanza_dependency/en/pretrain/conll17.pt`

#### 2.2.4 Constituency Parsing

仓库：[stanfordnlp/stanza-en · v1.13.0](https://huggingface.co/stanfordnlp/stanza-en/tree/v1.13.0)

- 下载：`models/constituency/ptb3-revised_electra-large.pt`\
  保存到：`large_files/stanza_da/ptb3-revised_electra-large.pt`

- 下载：`models/pretrain/conll17.pt`\
  保存到：`large_files/stanza_da/aux/pretrain/conll17.pt`

- 下载：`models/forward_charlm/1billion.pt`\
  保存到：`large_files/stanza_da/aux/forward_charlm/1billion.pt`

- 下载：`models/backward_charlm/1billion.pt`\
  保存到：`large_files/stanza_da/aux/backward_charlm/1billion.pt`

#### 2.2.5 ELECTRA（Named Entity Recognition 与 Constituency Parsing 共用）

仓库：[google/electra-large-discriminator](https://huggingface.co/google/electra-large-discriminator/tree/c13c3df7efadc2162f42588bd28eb4e187d602a5)

- 下载：`pytorch_model.bin`\
  保存到：`large_files/stanza_da/electra/pytorch_model.bin`

- 下载：`config.json`\
  保存到：`large_files/stanza_da/electra/config.json`

- 下载：`tokenizer.json`\
  保存到：`large_files/stanza_da/electra/tokenizer.json`

- 下载：`tokenizer_config.json`\
  保存到：`large_files/stanza_da/electra/tokenizer_config.json`

- 下载：`vocab.txt`\
  保存到：`large_files/stanza_da/electra/vocab.txt`

#### 2.2.6 Stanford CoreNLP

仓库：[stanfordnlp/CoreNLP](https://github.com/stanfordnlp/CoreNLP)

- 下载：[`stanford-corenlp-4.5.10.zip`](https://stanfordnlp.github.io/CoreNLP/history.html)
- 解压后将文件夹内的全部内容复制到 `large_files/stanford-corenlp/`。
