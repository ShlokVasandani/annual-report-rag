import json
import numpy as np
from sentence_transformers import SentenceTransformer

from search import top_k
from bm25 import tokenize, doc_freq, bm25_scores
from hybrid import rrf

def first_hit_rank(ids: list, chunks: list[dict], company: str, pages: list[int]) -> int:
    for rank, i in enumerate(ids, start=1):
        c = chunks[i]
        if c["company"] == company and c["page"] in pages:
            return rank
    return 0                       # not found

def evaluate(search, questions, chunks):
    ranks = []
    for t in questions:
        ids = search(t["question"])[:10]
        ranks.append(first_hit_rank(ids, chunks, t["company"], t["pages"]))
    hit5 = sum(1 for r in ranks if 0 < r <= 5) / len(ranks)   # found, and in the top 5
    mrr = sum(1 / r for r in ranks if r > 0) / len(ranks)     # 1 over the position (top 10)
    return round(hit5, 2), round(mrr, 2)

if __name__ == "__main__":
    model = SentenceTransformer("all-MiniLM-L6-v2")
    with open("data/questions.json") as f:
        questions = json.load(f)

    for kind in ["fixed", "para"]:
        with open(f"data/processed/chunks_{kind}.json") as f:
            chunks = json.load(f)
        vecs = np.load(f"data/processed/vecs_{kind}.npy")
        tokens = [tokenize(c["text"]) for c in chunks]
        df = doc_freq(tokens)

        def vector_search(q):
            return list(top_k(model.encode(q), vecs, 50))

        def bm25_search(q):
            return list(np.argsort(bm25_scores(tokenize(q), tokens, df))[::-1][:50])

        def hybrid_search(q):
            return rrf([vector_search(q), bm25_search(q)])

        for name, fn in [("vector", vector_search), ("bm25", bm25_search), ("hybrid", hybrid_search)]:
            print(kind, name, evaluate(fn, questions, chunks))
