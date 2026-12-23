import json
import re
import time
import numpy as np
from dotenv import load_dotenv
from google.genai import errors
from sentence_transformers import SentenceTransformer

from answer import retrieve, build_prompt, ask_gemini
from bm25 import tokenize, doc_freq
from evaluate import first_hit_rank


def ask(prompt: str, tries: int = 4) -> str:
    for attempt in range(tries):
        try:
            return ask_gemini(prompt)
        except (errors.ServerError, errors.ClientError) as e:
            if attempt == tries - 1 or (isinstance(e, errors.ClientError) and e.code != 429):
                raise
            time.sleep(60)


if __name__ == "__main__":
    load_dotenv()
    model = SentenceTransformer("all-MiniLM-L6-v2")
    with open("data/questions.json") as f:
        questions = json.load(f)
    with open("data/processed/chunks_fixed.json") as f:
        chunks = json.load(f)
    for c in chunks:
        c["text"] = c["text"].replace("`", "₹")
        if c["company"] == "LnT":
            c["text"] = c["text"].replace("¢", "₹")
            c["text"] = re.sub(r"\bJ\s?(?=\d)", "₹ ", c["text"])
    vecs = np.load("data/processed/vecs_fixed.npy")
    tokens = [tokenize(c["text"]) for c in chunks]
    df = doc_freq(tokens)
    index = {id(c): i for i, c in enumerate(chunks)}

    found = []
    ranks = []
    for t in questions:
        retrieved = retrieve(t["question"], t["company"], model, chunks, vecs, tokens, df)
        ids = [index[id(c)] for c in retrieved]
        ranks.append(first_hit_rank(ids, chunks, t["company"], t["pages"]))
        found.append(retrieved)

    n = len(ranks)
    summary = (
        f"With company filter: hit@5 {sum(0 < r <= 5 for r in ranks) / n:.2f}, "
        f"hit@10 {sum(r > 0 for r in ranks) / n:.2f}"
    )
    print(summary)

    with open("data/answers.md", "w") as out:
        out.write(summary + "\n\n")
        for number, (t, retrieved, rank) in enumerate(zip(questions, found, ranks), start=1):
            answer = ask(build_prompt(t["question"], retrieved))
            out.write(
                f"## {number}. {t['company']}: {t['question']}\n"
                f"Expected pages: {t['pages']} | Found at rank: {rank or 'not found'}\n\n"
                f"{answer}\n\n"
            )
            out.flush()
            print(f"{number}/{n} done")
            time.sleep(5)
