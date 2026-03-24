"""
utils/embeddings.py
───────────────────
Embedding model wrapper.
Defaults to local sentence-transformers (no API key required).
Can be swapped to OpenAI text-embedding-3-small via settings.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Union

from langchain_core.embeddings import Embeddings
from config.settings import settings


@lru_cache(maxsize=1)
def get_embedding_model() -> Embeddings:
    """
    Returns the embedding model singleton.
    Caches on first call to avoid reloading the model repeatedly.
    """
    model_name = settings.embedding_model

    # ── OpenAI embeddings ──────────────────────────────────────────
    if model_name.startswith("text-embedding") and settings.openai_api_key:
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model=model_name,
            openai_api_key=settings.openai_api_key,
        )

    # ── Local sentence-transformers (default) ──────────────────────
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convenience wrapper — embed a list of strings."""
    model = get_embedding_model()
    return model.embed_documents(texts)


def embed_query(query: str) -> list[float]:
    """Embed a single query string."""
    model = get_embedding_model()
    return model.embed_query(query)
