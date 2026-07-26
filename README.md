# Aircraft Maintenance RAG

A small Retrieval-Augmented Generation (RAG) pipeline that answers questions
about aircraft maintenance recordkeeping, inspection/repair practices, and
Airworthiness Directive (AD) compliance, grounded in a local document corpus.

**Stack:** LangChain · ChromaDB · Google Gemini (`gemini-embedding-001` for
embeddings, `gemini-flash-latest` for generation) · Streamlit

## What this is (and isn't)

- **Corpus:** 3 short reference documents I wrote, summarizing real FAA
  guidance topics (maintenance records, inspection/repair methods, AD
  compliance). These are original summaries for demonstration purposes, not
  scraped or reproduced FAA text — I did not have a way to bulk-download the
  actual FAA PDFs in the time available. Swapping in real source PDFs
  (e.g. FAA Advisory Circulars) requires no code changes — just drop `.txt`
  or `.pdf` files into `/corpus` and re-run `ingest.py`.
- **Focus of the project:** the retrieval + grounding + hallucination-control
  pipeline itself, not the size or authority of the corpus.

## How it works

1. `ingest.py` loads documents from `/corpus`, splits them into ~500-token
   chunks, embeds them with Gemini, and persists them to a local ChromaDB store.
2. `app.py` (Streamlit) embeds the user's question, retrieves the top-4
   most similar chunks, and asks Gemini to answer **using only that context**
   — the prompt explicitly instructs the model to say it doesn't know rather
   than guess, which is the hallucination-reduction control.
3. `eval.py` runs a fixed set of in-scope and out-of-scope questions so you
   can manually check faithfulness (does the answer match the source?) and
   correct refusal behavior (does it decline when the corpus doesn't cover it?).

## Setup

```bash
pip install -r requirements.txt
export GOOGLE_API_KEY="your-key-here"   # free key: https://aistudio.google.com/apikey

python ingest.py      # builds the vector store (run once, or after changing /corpus)
streamlit run app.py  # launches the UI locally
```

To run the eval questions:
```bash
python eval.py
```

## Deploying (Streamlit Community Cloud)

1. Push this repo to GitHub (make sure `.gitignore` excludes `chroma_db/`).
2. Go to [share.streamlit.io](https://share.streamlit.io), connect the repo,
   set the main file to `app.py`.
3. In the app's **Secrets**, add:
   ```toml
   GOOGLE_API_KEY = "your-key-here"
   ```
4. `chroma_db/` is gitignored, so it won't exist on first deploy — `app.py`
   detects this and automatically runs the ingestion step on first load
   (you'll see a one-time "building the vector store" spinner).

## Possible next steps (not yet implemented)

- Hybrid search (BM25 + vector) for exact-term queries like AD numbers.
- Automated faithfulness scoring (e.g. RAGAS) instead of manual eval review.
- Expanding the corpus to real FAA Advisory Circular PDFs.
