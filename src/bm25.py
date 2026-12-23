import re
import math
import numpy as np
def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.findall(r"[a-z0-9]+", text)
    return text
def doc_freq(docs: list[list[str]]) -> dict[str, int]:
    df = {}
    for words in docs:
        for w in set(words):        
            df[w] = df.get(w, 0) + 1      
    return df
def idf(N: int, df: int) -> float:
    return (math.log( (N - df + 0.5) / (df + 0.5) + 1 ))
def tf_part(tf: int, length: int, avg_length: float, k1: float = 1.5, b: float = 0.75) -> float:
    return tf * (k1 + 1) / ( tf + k1 * (1 - b + b * length / avg_length) )
def bm25_scores(query: list[str], docs: list[list[str]], df: dict[str, int]) -> np.ndarray:
    N = len(docs)
    avg_length = sum(len(d) for d in docs) / N
    scores = np.zeros(N)                     # one score per chunk, starting at 0

    for i, words in enumerate(docs):
        for w in query:
            tf = words.count(w)              # times w appears in this chunk
            if tf > 0:
                scores[i] += idf(N, df[w]) * tf_part(tf,len(words), avg_length)
    return scores