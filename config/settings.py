"""
config/settings.py
──────────────────
Central configuration for the ESG Agentic RAG system.
Reads from environment variables / .env file.
"""
from __future__ import annotations

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────
    openai_api_key: str = ""
    google_api_key: str = ""
    llm_model: str = "gpt-4o"
    llm_temperature: float = 0.0
    demo_mode: bool = False   # If True, uses mock LLM responses (no API key needed)

    # ── Embeddings ────────────────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"

    # ── Vector DB ────────────────────────────────────────────────────
    chroma_db_path: str = "./chroma_db"
    regulations_collection: str = "esg_regulations"
    company_reports_collection: str = "company_reports"

    # ── Web Search ───────────────────────────────────────────────────
    tavily_api_key: str = ""

    # ── Unstructured.io ──────────────────────────────────────────────
    unstructured_api_key: str = ""
    unstructured_api_url: str = "https://api.unstructuredapp.io"
    use_unstructured_cloud: bool = False  # True = cloud, False = local pip

    # ── Agent Behaviour ───────────────────────────────────────────────
    max_research_iterations: int = 5
    max_critique_loops: int = 2
    retrieval_top_k: int = 6
    min_confidence_threshold: float = 0.60  # below this → INSUFFICIENT_DATA

    # ── Logging ──────────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── Project Paths ─────────────────────────────────────────────────
    @property
    def base_dir(self) -> Path:
        return Path(__file__).parent.parent

    @property
    def sample_docs_dir(self) -> Path:
        return self.base_dir / "sample_docs"

    @property
    def regulations_dir(self) -> Path:
        return self.sample_docs_dir / "regulations"

    @property
    def company_reports_dir(self) -> Path:
        return self.sample_docs_dir / "company_reports"


# Singleton
settings = Settings()
