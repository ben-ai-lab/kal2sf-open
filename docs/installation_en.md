# Environment Setup and Model Download

## 1. Runtime Environment

- Python: [Python 3.10](https://www.python.org/downloads/) is recommended
- Java: [JDK 11](https://adoptium.net/temurin/releases/?version=11) is recommended
- Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## 2. Model Download

### 2.1 Automatic download (recommended)

Just run [NLP_stanza_toolkit.py](../nlp_module/NLP_stanza_toolkit.py)

```bash
python -B nlp_module/NLP_stanza_toolkit.py --download-models
```

### 2.2 Manual download (fallback)

#### 2.2.1 Stanza Resources File

Repository: [stanfordnlp/stanza-resources](https://github.com/stanfordnlp/stanza-resources)

- Download: `resources_1.12.0.json`\
  Save one copy to each of: `large_files/stanza_resources/resources.json` and `large_files/stanza_dependency/resources.json`

#### 2.2.2 Named Entity Recognition

Repository: [stanfordnlp/stanza-en · v1.12.0](https://huggingface.co/stanfordnlp/stanza-en/tree/v1.12.0)

- Download: `models/tokenize/combined.pt`\
  Save to: `large_files/stanza_resources/en/tokenize/combined.pt`

- Download: `models/mwt/combined.pt`\
  Save to: `large_files/stanza_resources/en/mwt/combined.pt`

- Download: `models/forward_charlm/1billion.pt`\
  Save to: `large_files/stanza_resources/en/forward_charlm/1billion.pt`

- Download: `models/backward_charlm/1billion.pt`\
  Save to: `large_files/stanza_resources/en/backward_charlm/1billion.pt`

- Download: `models/ner/ontonotes_electra-large.pt`\
  Save to: `large_files/stanza_resources/en/ner/ontonotes_electra-large.pt`

- Download: `models/pretrain/fasttextcrawl.pt`\
  Save to: `large_files/stanza_resources/en/pretrain/fasttextcrawl.pt`

#### 2.2.3 Universal Dependency

Repository: [stanfordnlp/stanza-en · v1.12.0](https://huggingface.co/stanfordnlp/stanza-en/tree/v1.12.0)

- Download: `models/tokenize/combined.pt`\
  Save to: `large_files/stanza_dependency/en/tokenize/combined.pt`

- Download: `models/mwt/combined.pt`\
  Save to: `large_files/stanza_dependency/en/mwt/combined.pt`

- Download: `models/forward_charlm/1billion.pt`\
  Save to: `large_files/stanza_dependency/en/forward_charlm/1billion.pt`

- Download: `models/backward_charlm/1billion.pt`\
  Save to: `large_files/stanza_dependency/en/backward_charlm/1billion.pt`

- Download: `models/pos/combined_charlm.pt`\
  Save to: `large_files/stanza_dependency/en/pos/combined_charlm.pt`

- Download: `models/lemma/combined_nocharlm.pt`\
  Save to: `large_files/stanza_dependency/en/lemma/combined_nocharlm.pt`

- Download: `models/depparse/combined_charlm.pt`\
  Save to: `large_files/stanza_dependency/en/depparse/combined_charlm.pt`

- Download: `models/pretrain/conll17.pt`\
  Save to: `large_files/stanza_dependency/en/pretrain/conll17.pt`

#### 2.2.4 Constituency Parsing

Repository: [stanfordnlp/stanza-en · v1.13.0](https://huggingface.co/stanfordnlp/stanza-en/tree/v1.13.0)

- Download: `models/constituency/ptb3-revised_electra-large.pt`\
  Save to: `large_files/stanza_da/ptb3-revised_electra-large.pt`

- Download: `models/pretrain/conll17.pt`\
  Save to: `large_files/stanza_da/aux/pretrain/conll17.pt`

- Download: `models/forward_charlm/1billion.pt`\
  Save to: `large_files/stanza_da/aux/forward_charlm/1billion.pt`

- Download: `models/backward_charlm/1billion.pt`\
  Save to: `large_files/stanza_da/aux/backward_charlm/1billion.pt`

#### 2.2.5 ELECTRA (shared by Named Entity Recognition and Constituency Parsing)

Repository: [google/electra-large-discriminator](https://huggingface.co/google/electra-large-discriminator/tree/c13c3df7efadc2162f42588bd28eb4e187d602a5)

- Download: `pytorch_model.bin`\
  Save to: `large_files/stanza_da/electra/pytorch_model.bin`

- Download: `config.json`\
  Save to: `large_files/stanza_da/electra/config.json`

- Download: `tokenizer.json`\
  Save to: `large_files/stanza_da/electra/tokenizer.json`

- Download: `tokenizer_config.json`\
  Save to: `large_files/stanza_da/electra/tokenizer_config.json`

- Download: `vocab.txt`\
  Save to: `large_files/stanza_da/electra/vocab.txt`

#### 2.2.6 Stanford CoreNLP

Repository: [stanfordnlp/CoreNLP](https://github.com/stanfordnlp/CoreNLP)

- Download: [`stanford-corenlp-4.5.10.zip`](https://stanfordnlp.github.io/CoreNLP/history.html)
- After extracting the ZIP file, copy all contents of the extracted folder to `large_files/stanford-corenlp/`.
