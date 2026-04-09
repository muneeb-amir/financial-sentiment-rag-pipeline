import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def build_index(sentences):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(sentences)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))

    return index, embeddings

def retrieve(query, sentences, index, model, k=3):
    q_emb = model.encode([query])
    D, I = index.search(q_emb, k)
    return [sentences[i] for i in I[0]]