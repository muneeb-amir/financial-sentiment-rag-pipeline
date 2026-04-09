from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

def load_finbert(path):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    return tokenizer, model

def predict(texts, tokenizer, model):
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
    outputs = model(**inputs)
    preds = torch.argmax(outputs.logits, dim=1)
    return preds