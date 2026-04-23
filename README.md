# SA-RAG: Sentiment-Aware RAG for Indonesian Stock Investment QA

A **Sentiment-Aware Retrieval-Augmented Generation (SA-RAG)** system that answers
investment questions about Indonesian stocks by combining:

1. **Indonesian investor sentiment** – classified from tweets using a fine-tuned
   IndoBERT model
2. **Official financial documents** – annual reports, financial statements, and
   company profiles from the Indonesia Stock Exchange (IDX)

Target equities: **BBCA, BBRI, TLKM, ASII, GOTO** (5 large-cap IDX stocks)

---

## System Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                    SA-RAG Pipeline                  │
│                                                     │
│  ┌──────────────┐    ┌─────────────────────────┐   │
│  │  Financial   │    │   Sentiment Module      │   │
│  │  Retriever   │    │  (IndoBERT fine-tuned)  │   │
│  │  (FAISS +    │    │  → predict_sentiment()  │   │
│  │   mE5-large) │    │  → aggregate_sentiment()│   │
│  └──────┬───────┘    └───────────┬─────────────┘   │
│         │                        │                  │
│         ▼                        ▼                  │
│  ┌────────────────────────────────────────────┐    │
│  │           Prompt Builder                   │    │
│  │  System Instr. + Docs + Sentiment + Query  │    │
│  └──────────────────────┬─────────────────────┘    │
│                         ▼                          │
│              ┌─────────────────────┐               │
│              │  SARAGGenerator     │               │
│              │  (GPT-4o-mini)      │               │
│              └──────────┬──────────┘               │
└─────────────────────────┼───────────────────────────┘
                          ▼
                     Answer (Bahasa Indonesia)
```

### Component Overview

| Component | File | Description |
|-----------|------|-------------|
| Sentiment Training | `src/sentiment/train.py` | Fine-tune IndoBERT on ID-SMSA |
| Sentiment Inference | `src/sentiment/predict.py` | Classify tweets + aggregate |
| PDF Chunker | `src/retrieval/chunker.py` | Parse PDFs + token-level chunking |
| Embedder | `src/retrieval/embedder.py` | mE5-large embeddings + FAISS index |
| Retriever | `src/retrieval/retriever.py` | Top-k semantic search |
| Prompt Builder | `src/generation/prompt_builder.py` | Assemble RAG prompt |
| Generator | `src/generation/generator.py` | GPT-4o-mini answer generation |
| QA Dataset | `src/evaluation/qa_dataset.py` | Load / generate QA pairs |
| RAGAS Eval | `src/evaluation/ragas_eval.py` | Faithfulness + relevance scores |
| CLI | `main.py` | Argparse command-line interface |

---

## Installation

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (optional but recommended for IndoBERT training)

### Setup

```bash
# Clone the repository
git clone https://github.com/dartyourt/sa-rag-idx-stock-qa.git
cd sa-rag-idx-stock-qa

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create .env file
cp .env.example .env   # then edit .env with your keys
```

### `.env` Configuration

```dotenv
OPENAI_API_KEY=sk-...          # Required for generation and evaluation
OPENAI_MODEL=gpt-4o-mini       # LLM model (default: gpt-4o-mini)
DATA_DIR=data/raw/pdf          # PDF documents root directory
INDEX_DIR=models/faiss-index   # FAISS index directory
SENTIMENT_MODEL_DIR=models/indobert-sentiment
SMSA_DATA_PATH=data/raw/id_smsa/ID-SMSA.csv
QA_PATH=evaluation/qa_pairs.json
TOP_K=5
```

### Data Preparation

1. **ID-SMSA Dataset** – Download from
   [Mendeley Data](https://data.mendeley.com/datasets/x974xf4j9z/1) and place at
   `data/raw/id_smsa/ID-SMSA.csv`

2. **IDX Documents** – Download annual reports and financial statements from the
   [IDX website](https://www.idx.co.id/en/listed-companies/company-reports/) and
   place them under `data/raw/pdf/<EQUITY>/`:

   ```
   data/raw/pdf/
   ├── BBCA/
   │   ├── annual_report_2023.pdf
   │   └── financial_statement_2023.pdf
   ├── BBRI/
   ├── TLKM/
   ├── ASII/
   └── GOTO/
   ```

---

## Usage

### 1. Train Sentiment Model

```bash
python main.py train-sentiment

# With back-translation augmentation
python main.py train-sentiment --augment
```

### 2. Build Knowledge Base Index

```bash
# Index a single equity
python main.py build-index --equity BBCA

# Index all 5 equities
python main.py build-index --all
```

### 3. Ask an Investment Question

```bash
python main.py ask --query "Bagaimana pertumbuhan pendapatan BBCA pada tahun 2023?" --equity BBCA

python main.py ask --query "Apa strategi ekspansi digital TLKM?" --equity TLKM
```

### 4. Run RAGAS Evaluation

```bash
# Evaluate all system variants (B1, B2, SA-RAG)
python main.py evaluate --system all

# Evaluate a single system
python main.py evaluate --system sa-rag
```

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| `notebooks/01_eda_idsmsa.ipynb` | EDA on ID-SMSA dataset (class distribution, word clouds, tweet length) |
| `notebooks/02_sentiment_training.ipynb` | IndoBERT training, confusion matrix, loss curves |
| `notebooks/03_knowledge_base.ipynb` | Build FAISS index, embedding verification, sample retrieval |
| `notebooks/04_evaluation.ipynb` | Full B1/B2/SA-RAG comparison with RAGAS scores and charts |

Notebooks are designed to run on **Google Colab** – install cells are included.

---

## Evaluation

The system is evaluated using the [RAGAS](https://github.com/explodinggradients/ragas)
framework with GPT-4o as the judge, measuring:

- **Faithfulness** – Does the answer stay true to the retrieved context?
- **Answer Relevancy** – Does the answer address the user's question?

Results are broken down across 3 question categories:

| Category | Description |
|----------|-------------|
| `fundamental` | Questions about financial fundamentals (revenue, assets, etc.) |
| `market_condition` | Questions about market trends and macro factors |
| `sentiment_dependent` | Questions about investor sentiment and market mood |

---

## Datasets

- **ID-SMSA**: Indonesian Stock Market Sentiment Analysis dataset
  ([Mendeley Data](https://data.mendeley.com/datasets/x974xf4j9z/1))
- **IDX Documents**: Annual reports and financial statements from
  [Indonesia Stock Exchange](https://www.idx.co.id/en/listed-companies/company-reports/)

---

## Citation

If you use this work in your research, please cite:

```bibtex
@inproceedings{sarag2026icicosindostockqa,
  title     = {SA-RAG: Sentiment-Aware Retrieval-Augmented Generation for
               Indonesian Stock Investment Question Answering},
  booktitle = {Proceedings of the International Conference on Information,
               Communication and Cybersecurity (ICICoS) 2026},
  year      = {2026},
}
```

---

## License

This project is released under the **MIT License**.

```
MIT License

Copyright (c) 2026 SA-RAG Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
```
