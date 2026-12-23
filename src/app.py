import json
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from answer import retrieve, build_prompt, ask_gemini
from bm25 import tokenize, doc_freq

load_dotenv()


@st.cache_resource(show_spinner="Loading reports (first time only)...")
def load_data():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    with open("data/processed/chunks_fixed.json") as f:
        chunks = json.load(f)
    vecs = np.load("data/processed/vecs_fixed.npy")
    tokens = [tokenize(c["text"]) for c in chunks]
    return model, chunks, vecs, tokens, doc_freq(tokens)


st.title("Ask Indian annual reports")
model, chunks, vecs, tokens, df = load_data()
companies = sorted({c["company"] for c in chunks})

with st.form("ask"):
    company = st.selectbox("Company", ["All companies"] + companies)
    question = st.text_input("Question", placeholder="What was TCS's attrition rate?")
    asked = st.form_submit_button("Ask")

if asked and question.strip():
    chosen = "" if company == "All companies" else company
    with st.spinner("Searching the reports..."):
        retrieved = retrieve(question, chosen, model, chunks, vecs, tokens, df)
        try:
            answer = ask_gemini(build_prompt(question, retrieved))
        except Exception as e:
            st.error(f"Gemini request failed: {e}")
            st.stop()

    st.markdown(answer.replace("$", "\\$"))  # stop $ being read as maths
    st.subheader("Source chunks sent to the model")
    for c in retrieved:
        with st.expander(f"{c['company']}, page {c['page']}"):
            st.code(c["text"], language=None, wrap_lines=True)
