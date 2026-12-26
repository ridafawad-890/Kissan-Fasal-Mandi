"""Retrieval over the FAISS index for Kissan Fasal & Mandi RAG."""

import os

import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import config
import ingest


def _index_exists() -> bool:
    return all(
        os.path.isfile(os.path.join(config.VECTORSTORE_DIR, name))
        for name in ("index.faiss", "index.pkl")
    )


@st.cache_resource(show_spinner="Preparing knowledge base (first time may take a few minutes)...")
def load_vectorstore() -> FAISS:
    """Load the FAISS index, building it from data/ if it is missing."""
    if not _index_exists():
        ingest.main()
    if not _index_exists():
        raise FileNotFoundError(
            "No search index could be built. Add .pdf or .txt files "
            "to the data/ folder in the GitHub repository."
        )

    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return FAISS.load_local(
        config.VECTORSTORE_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def retrieve_context(query: str, top_k: int = config.TOP_K) -> list[dict]:
    """Return the top_k chunks. Lower score means more similar."""
    if not query or not query.strip():
        return []

    results = load_vectorstore().similarity_search_with_score(query.strip(), k=top_k)
    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", 1),
            "score": float(score),
        }
        for doc, score in results
    ]
