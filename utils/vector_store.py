"""
utils/vector_store.py
─────────────────────
ChromaDB vector store manager.
Provides two persistent collections:
  - esg_regulations     : regulatory text chunks
  - company_reports     : company ESG/CSR report chunks
"""
from __future__ import annotations

import logging
import uuid
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from config.settings import settings
from utils.embeddings import get_embedding_model

logger = logging.getLogger(__name__)

# ── ChromaDB persistent client ────────────────────────────────────────

def _get_chroma_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(
        path=settings.chroma_db_path,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_vector_store(collection_name: str) -> Chroma:
    """Return a LangChain Chroma wrapper for the given collection."""
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embedding_model(),
        persist_directory=settings.chroma_db_path,
        collection_metadata={"hnsw:space": "cosine"},
    )


def get_regulations_store() -> Chroma:
    return get_vector_store(settings.regulations_collection)


def get_company_reports_store() -> Chroma:
    return get_vector_store(settings.company_reports_collection)


# ── Upsert documents ──────────────────────────────────────────────────

def upsert_documents(
    docs: list[Document],
    collection_name: str,
) -> int:
    """
    Add or update documents in the vector store.
    Returns the number of chunks upserted.
    """
    if not docs:
        logger.warning("upsert_documents called with empty doc list")
        return 0

    store = get_vector_store(collection_name)
    ids = [str(uuid.uuid4()) for _ in docs]
    store.add_documents(documents=docs, ids=ids)
    logger.info(f"Upserted {len(docs)} chunks into '{collection_name}'")
    return len(docs)


# ── Similarity search with metadata filtering ─────────────────────────

def similarity_search(
    query: str,
    collection_name: str,
    k: int = 6,
    metadata_filter: Optional[dict] = None,
) -> list[Document]:
    """
    Search the vector store for the most relevant chunks.

    Args:
        query:           Natural language search query
        collection_name: Which collection to search
        k:               Number of results to return
        metadata_filter: Optional Chroma where-filter dict
                         e.g. {"document_type": "regulation"}
    """
    store = get_vector_store(collection_name)
    try:
        if metadata_filter:
            results = store.similarity_search(query, k=k, filter=metadata_filter)
        else:
            results = store.similarity_search(query, k=k)
        logger.debug(f"search '{query[:60]}' → {len(results)} results from '{collection_name}'")
        return results
    except Exception as e:
        logger.error(f"Vector search failed: {e}")
        return []


def similarity_search_with_score(
    query: str,
    collection_name: str,
    k: int = 6,
    metadata_filter: Optional[dict] = None,
) -> list[tuple[Document, float]]:
    """Same as similarity_search but returns (doc, score) tuples."""
    store = get_vector_store(collection_name)
    try:
        if metadata_filter:
            return store.similarity_search_with_score(query, k=k, filter=metadata_filter)
        return store.similarity_search_with_score(query, k=k)
    except Exception as e:
        logger.error(f"Vector search with score failed: {e}")
        return []


def get_collection_count(collection_name: str) -> int:
    """Return the number of documents in a collection."""
    try:
        client = _get_chroma_client()
        col = client.get_collection(collection_name)
        return col.count()
    except Exception:
        return 0
