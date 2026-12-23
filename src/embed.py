import json
import numpy as np
from sentence_transformers import SentenceTransformer

def embed_chunks(chunks: list[dict], model: SentenceTransformer) -> np.ndarray:
    texts = [c['text'] for c in chunks]             
    return model.encode(texts, batch_size=64, show_progress_bar=True)

if __name__ == "__main__":
    model = SentenceTransformer("all-MiniLM-L6-v2")
    for name in ["fixed", "para"]:
        with open(f"data/processed/chunks_{name}.json") as f:
            chunks = json.load(f)
        vecs = embed_chunks(chunks, model)
        np.save(f"data/processed/vecs_{name}.npy", vecs)
        print(name, vecs.shape)