# Financial Sentiment Analysis Pipeline (FinBERT + LLM + RAG)

An end-to-end NLP pipeline for financial sentiment analysis combining topic modeling, transformer models, and retrieval-augmented generation.

---

## Overview

This project implements and compares:

- FinBERT (pretrained + fine-tuned)
- Local LLM (zero/few-shot)
- RAG-enhanced sentiment analysis
- LDA topic modeling

---

## Results

| Model                | Accuracy |
|---------------------|---------|
| FinBERT (pretrained)| 4%      |
| Local LLM           | 25.7%   |
| RAG + LLM           | 25.7%   |
| Fine-tuned FinBERT  | 92.7%   |

Fine-tuning significantly improves performance.

---

## Project Structure

```
├── notebooks/
│   └── pipeline.ipynb
├── src/
├── artifacts/
│   ├── finbert-finetuned/
│   ├── rag/
│   └── results/
├── README.md
├── requirements.txt
```

---

## Features

- LDA Topic Modeling
- FinBERT Sentiment Analysis
- Local LLM Classification
- RAG-based reasoning
- Model fine-tuning

---

## Installation

```bash
git clone https://github.com/your-username/financial-sentiment-rag-pipeline.git
cd financial-sentiment-rag-pipeline

pip install -r requirements.txt
```

---

## Run

```bash
python src/train_finetune.py
```

---

## Key Insights

- Pretrained models fail without domain adaptation
- RAG does not help without strong knowledge base
- Fine-tuning is critical for financial NLP tasks