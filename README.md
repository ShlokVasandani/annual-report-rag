# Ask Indian Annual Reports

A retrieval-augmented generation (RAG) system built from scratch over the FY2025-26 annual reports of 10 Indian companies. Ask a question and get an answer with `[Company, page N]` citations.

**Live app:** https://shlokvasandani-annual-report-rag-srcapp-az9ind.streamlit.app

**Companies:** Asian Paints, Bharti Airtel, HDFC Bank, HUL, ICICI Bank, Infosys, ITC, L&T, Reliance, TCS

## Problem

Annual reports run to hundreds of pages. A language model on its own may give outdated or made-up figures, with no way to check them. This app finds the relevant passages first and asks the model to answer only from them.

No LangChain, LlamaIndex or FAISS: chunking, vector search, BM25, rank fusion and evaluation are written in Python and NumPy.

## How it works

```mermaid
flowchart TD
    A[PDF reports] --> B[Extract and clean text - PyMuPDF]
    B --> C[Chunks: 150 words, 30 overlap]
    C --> D[Embeddings: all-MiniLM-L6-v2]
    Q[Question + company filter] --> E[Vector search: cosine similarity]
    Q --> F[Keyword search: BM25]
    D --> E
    C --> F
    E --> G[Reciprocal rank fusion]
    F --> G
    G --> H[Top 10 chunks]
    H --> I[Gemini: answer with citations]
```

4,043 PDF pages became 18,406 chunks.

## Results

20 questions, two per company. A hit means a chunk from the correct company and page was retrieved.

| Chunking | Search | Hit rate@5 | MRR (top 10) |
|---|---|---|---|
| Fixed size | Vector | 0.55 | 0.37 |
| Fixed size | BM25 | 0.55 | 0.44 |
| Fixed size | **Hybrid** | **0.75** | 0.53 |
| Paragraph | Vector | 0.55 | 0.40 |
| Paragraph | BM25 | 0.50 | 0.40 |
| Paragraph | Hybrid | 0.70 | **0.62** |

Hybrid beat both single methods with both chunking styles. With only 20 questions, one question moves hit rate by 0.05, so fixed and paragraph chunking are too close to call.

**About the test set:** the questions were drafted with AI help from the extracted text, and the page numbers have not all been checked by hand against the PDFs. The scores in the table are measured without the company filter.

### The app's own setup

With the company filter on and 10 chunks sent to the model (fixed chunks, hybrid search), on the same 20 questions:

| Measure | Result |
|---|---|
| Hit rate@5 | 0.80 |
| Hit rate@10 | 0.90 |
| Answers matching the expected answer | 19 of 20 |

The one miss was ICICI Bank's net non-performing asset ratio, where the app replied "This data does not exist". Answers were compared with the test set's expected answers, which were not all checked against the PDFs. Run it with `python src/check.py`.

## Known limits

- **Charts can be read wrongly.** PDF extraction separates a chart's labels from its numbers. For HDFC Bank's employee turnover chart, the app gave all four years the wrong values while citing the correct page. A citation shows where to check; it does not guarantee the answer.
- **Tables lose their column headings** when flattened to text.
- **Missed pages.** For TCS's attrition rate, the first version answered "This data does not exist" because the right page was not retrieved. Adding a company filter and sending 10 chunks instead of 5 fixed that question.
- Page numbers are PDF viewer pages, not the printed ones.

## What I learned

- Keyword and vector search fail in different ways, so combining their rankings helps.
- A bad answer is often a retrieval failure. Looking at the source chunks shows which part broke.
- A small bug matters: losing the last buffer while chunking silently dropped thousands of chunks.
- Evaluation is what turns "it seems to work" into a number.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your-key" > .env
streamlit run src/app.py
```

To rebuild the data, put the report PDFs in `data/raw/`, then run `python src/extract.py`, `python src/chunk.py`, `python src/embed.py` and `python src/evaluate.py`.

## Next steps

- Layout-aware extraction for charts and tables
- Hand-check the test set and add everyday-worded questions
- Fix the other ways the rupee sign is extracted in some reports

---

Text in `data/processed/` is extracted from the companies' publicly released annual reports, which remain their property.
