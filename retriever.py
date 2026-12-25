"""Retrieval over the saved FAISS index for Kissan Fasal & Mandi RAG."""

import os

import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import config


def _check_index_files() -> None:
    """Raise a clear error if the saved index is missing."""
    missing = [
        name for name in ("index.faiss", "index.pkl")
        if not os.path.isfile(os.path.join(config.VECTORSTORE_DIR, name))
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} in {config.VECTORSTORE_DIR}. "
            "Run `!python ingest.py` first."
        )


@st.cache_resource(show_spinner="Loading knowledge base...")
def load_vectorstore() -> FAISS:
    """Load the embedding model and FAISS index once per app process."""
    _check_index_files()
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    # Deserialization unpickles index.pkl: only load an index you built yourself.
    return FAISS.load_local(
        config.VECTORSTORE_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def retrieve_context(query: str, top_k: int = config.TOP_K) -> list[dict]:
    """Return the top_k most relevant chunks for a query.

    `score` is the FAISS L2 distance: LOWER means more similar.
    """
    if not query or not query.strip():
        return []

    vectorstore = load_vectorstore()
    results = vectorstore.similarity_search_with_score(query.strip(), k=top_k)

    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", 1),
            "score": float(score),
        }
        for doc, score in results
    ]
