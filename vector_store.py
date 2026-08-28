import glob
import numpy as np
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")


def load_chunks(folder="docs"):
    chunks = []
    for filepath in glob.glob(f"{folder}/*.txt"):
        with open(filepath, "r", encoding="utf-8") as f:
            chunks.extend([line.strip() for line in f if line.strip()])
    return chunks


def build_index(chunks):
    return embedder.encode(chunks)


def vector_search(question, chunks, embeddings, top_k=2):
    q_emb = embedder.encode([question])[0]
    scores = np.dot(embeddings, q_emb) / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q_emb)
    )
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_idx]
