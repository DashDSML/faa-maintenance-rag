"""
Ingestion pipeline: loads .txt documents from /corpus, chunks them,
embeds them with Gemini's embedding model, and persists to a local
ChromaDB vector store.

Run once (or whenever the corpus changes):
    python ingest.py
"""

import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

CORPUS_DIR = "corpus"
PERSIST_DIR = "chroma_db"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 75


def main():
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit(
            "GOOGLE_API_KEY environment variable is not set. "
            "Get a free key at https://aistudio.google.com/apikey"
        )

    print(f"Loading documents from ./{CORPUS_DIR} ...")
    loader = DirectoryLoader(CORPUS_DIR, glob="*.txt", loader_cls=TextLoader)
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )

    print(f"Embedding chunks and writing to ./{PERSIST_DIR} ...")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    vectordb.persist()
    print("Done. Vector store is ready.")


if __name__ == "__main__":
    main()
