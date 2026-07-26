"""
Streamlit front-end for the RAG pipeline.

Retrieves relevant chunks from ChromaDB, injects them into a prompt with
strict grounding instructions, and asks Gemini to answer only from the
provided context -- refusing when the context is insufficient (this is
the hallucination-reduction control for the project).
"""

import os
import streamlit as st
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma

PERSIST_DIR = "chroma_db"
TOP_K = 4

GROUNDING_PROMPT = """You are an assistant answering questions ONLY using the provided \
context extracted from aircraft maintenance and airworthiness guidance documents.

Rules:
- Answer using ONLY the information in the context below.
- If the context does not contain enough information to answer confidently, say exactly: \
"I don't have enough information in the provided documents to answer that."
- Do not use outside knowledge, even if you believe you know the answer.
- Cite which document(s) you used by their source filename.

Context:
{context}

Question: {question}

Answer:"""


@st.cache_resource
def load_vectorstore():
    api_key = os.environ.get("GOOGLE_API_KEY")
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001", google_api_key=api_key
    )
    return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)


@st.cache_resource
def load_llm():
    api_key = os.environ.get("GOOGLE_API_KEY")
    return ChatGoogleGenerativeAI(
        model="gemini-flash-latest", google_api_key=api_key, temperature=0
    )


def answer_question(question: str, vectordb, llm):
    docs = vectordb.similarity_search(question, k=TOP_K)
    context = "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
        for d in docs
    )
    prompt = GROUNDING_PROMPT.format(context=context, question=question)
    response = llm.invoke(prompt)
    return response.content, docs


def main():
    st.set_page_config(page_title="Aircraft Maintenance RAG", page_icon="✈️")
    st.title("✈️ Aircraft Maintenance Guidance — RAG Demo")
    st.caption(
        "Retrieval-Augmented Generation over a small aviation maintenance "
        "corpus. Answers are grounded strictly in the retrieved documents."
    )

    if not os.environ.get("GOOGLE_API_KEY"):
        st.error(
            "GOOGLE_API_KEY is not set. Add it as an environment variable "
            "or a Streamlit secret named GOOGLE_API_KEY."
        )
        st.stop()

    if not os.path.isdir(PERSIST_DIR):
        with st.spinner("First run: building the vector store from /corpus..."):
            import ingest
            ingest.main()

    vectordb = load_vectorstore()
    llm = load_llm()

    question = st.text_input(
        "Ask a question about aircraft maintenance records, inspections, or ADs:",
        placeholder="e.g. What has to be included in a maintenance record entry?",
    )

    if question:
        with st.spinner("Retrieving relevant sections and generating an answer..."):
            answer, sources = answer_question(question, vectordb, llm)

        st.markdown("### Answer")
        st.write(answer)

        with st.expander("Retrieved source chunks (what the model actually saw)"):
            for i, d in enumerate(sources, 1):
                st.markdown(f"**{i}. {d.metadata.get('source', 'unknown')}**")
                st.text(d.page_content)

    st.divider()
    st.caption(
        "Corpus: 3 sample aviation maintenance guidance documents "
        "(maintenance records, inspection/repair methods, AD compliance). "
        "Built with LangChain + ChromaDB + Gemini."
    )


if __name__ == "__main__":
    main()
