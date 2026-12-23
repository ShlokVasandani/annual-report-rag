import numpy as np

def cosine_scores(query: np.ndarray, docs: np.ndarray) -> np.ndarray:
    return (docs @ query) / (np.linalg.norm(docs, axis=1) * np.linalg.norm(query))

def top_k(query: np.ndarray, docs: np.ndarray, k: int) -> np.ndarray:
    scores = cosine_scores(query, docs)
    order = np.argsort(scores)[::-1]      # positions, best first
    return order[:k]
