import json
import numpy as np
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

from search import top_k
from bm25 import tokenize, doc_freq, bm25_scores
from hybrid import rrf


def build_prompt(question: str, retrieved: list[dict]) -> str:
    context = ""
    for c in retrieved:
        context += f"[{c['company']}, page {c['page']}]\n{c['text']}\n\n"

    return f"""Answer the question using only the context below.

Rules:
1. After each fact, cite its source in this format: [Company, page N], for example [TCS, page 24]
2. If the context does not contain the answer, reply exactly: "This data does not exist".

Context:
{context}
Question: {question}"""


def keep_company(ids: list, chunks: list[dict], company: str) -> list:
    return [i for i in ids if chunks[i]["company"] == company]


def retrieve(question, company, model, chunks, vecs, tokens, df, k=10) -> list[dict]:
    # rank every chunk, filter by company, THEN keep the top 50 of each
    vector_ids = list(top_k(model.encode(question), vecs, len(chunks)))
    bm25_ids = list(np.argsort(bm25_scores(tokenize(question), tokens, df))[::-1])
    if company:
        vector_ids = keep_company(vector_ids, chunks, company)
        bm25_ids = keep_company(bm25_ids, chunks, company)
    best_ids = rrf([vector_ids[:50], bm25_ids[:50]])[:k]
    return [chunks[i] for i in best_ids]


def ask_gemini(prompt: str) -> str:
    client = genai.Client()  # reads GEMINI_API_KEY
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text


if __name__ == "__main__":
    load_dotenv()
    model = SentenceTransformer("all-MiniLM-L6-v2")
    with open("data/processed/chunks_fixed.json") as f:
        chunks = json.load(f)
    vecs = np.load("data/processed/vecs_fixed.npy")
    tokens = [tokenize(c["text"]) for c in chunks]
    df = doc_freq(tokens)

    companies = sorted({c["company"] for c in chunks})
    print("Companies:", ", ".join(companies))
    company = input("Company (press Enter for all): ").strip()
    if company and company not in companies:
        raise SystemExit("Unknown company, type it exactly as listed.")
    question = input("Question: ")

    retrieved = retrieve(question, company, model, chunks, vecs, tokens, df)

    print(ask_gemini(build_prompt(question, retrieved)))
    print("\nSources searched:")
    for c in retrieved:
        print(f"  {c['company']}, page {c['page']}")
