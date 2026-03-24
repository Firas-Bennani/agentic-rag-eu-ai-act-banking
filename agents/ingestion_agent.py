"""
agents/ingestion_agent.py
──────────────────────────
Element-aware PDF ingestion using Unstructured.io.
Extracts Text, Tables, and Images separately.
Enriches every chunk with compliance metadata before upserting to ChromaDB.

Metadata enriched per chunk:
  - source_file      : filename
  - page_number      : page
  - element_type     : text | table | title | image_caption | list_item
  - document_type    : regulation | company_report | audit | policy
  - compliance_year  : detected year (int)
  - regulatory_scope : detected scope (e.g. "Carbon Disclosure")
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.regulations import REGULATION_REGISTRY, find_regulations
from config.settings import settings
from utils.vector_store import get_company_reports_store, get_regulations_store, upsert_documents

logger = logging.getLogger(__name__)

# ── Text Splitter ─────────────────────────────────────────────────────
_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120,
    separators=["\n\n", "\n", ".", " "],
)


# ── Year detector ─────────────────────────────────────────────────────
_YEAR_RE = re.compile(r"\b(20\d{2})\b")

def _detect_year(text: str) -> Optional[int]:
    years: list[int] = [int(m) for m in _YEAR_RE.findall(text)]
    if not years:
        return None
    return int(Counter(years).most_common(1)[0][0])


# ── Scope detector ────────────────────────────────────────────────────
def _detect_scope(text: str) -> str:
    regs = find_regulations(text)
    if regs:
        return regs[0].scope
    return "General ESG"


# ── Low-level element extraction ──────────────────────────────────────

def _extract_elements_from_pdf(pdf_path: Path) -> list[dict]:
    """
    Use unstructured to extract elements from a PDF.
    Falls back to pdfplumber if unstructured is not installed.
    Returns a list of dicts: {type, text, page_number}
    """
    try:
        from unstructured.partition.pdf import partition_pdf
        from unstructured.documents.elements import Table, Title, NarrativeText, ListItem, Image

        logger.info(f"Parsing PDF with unstructured: {pdf_path.name}")
        elements = partition_pdf(
            filename=str(pdf_path),
            strategy="hi_res",
            infer_table_structure=True,
            extract_images_in_pdf=False,
        )

        result = []
        for el in elements:
            el_type = type(el).__name__.lower()  # narrativetext, table, title, etc.
            text = el.text.strip() if hasattr(el, "text") else ""
            page = el.metadata.page_number if hasattr(el, "metadata") else None

            # For Table elements get the HTML/text representation
            if hasattr(el, "metadata") and hasattr(el.metadata, "text_as_html"):
                text = el.metadata.text_as_html or text

            if text:
                result.append({"type": el_type, "text": text, "page_number": page})
        return result

    except ImportError:
        logger.warning("unstructured not installed — falling back to pdfplumber")
        return _extract_elements_pdfplumber(pdf_path)
    except Exception as e:
        logger.error(f"unstructured failed: {e} — falling back to pdfplumber")
        return _extract_elements_pdfplumber(pdf_path)


def _extract_elements_pdfplumber(pdf_path: Path) -> list[dict]:
    """Fallback: pdfplumber extraction (text + tables)."""
    try:
        import pdfplumber
    except ImportError:
        raise RuntimeError("Neither unstructured nor pdfplumber is installed.")

    logger.info(f"Parsing PDF with pdfplumber: {pdf_path.name}")
    result = []

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            # Extract raw text
            text = page.extract_text() or ""
            if text.strip():
                result.append({"type": "narrativetext", "text": text, "page_number": page_num})

            # Extract tables separately
            for table in page.extract_tables():
                if not table:
                    continue
                rows = ["\t".join(str(c) if c else "" for c in row) for row in table]
                table_text = "\n".join(rows)
                result.append({"type": "table", "text": table_text, "page_number": page_num})
    return result


# ── Main Ingestion Function ───────────────────────────────────────────

def ingest_pdf(
    pdf_path: Path,
    document_type: str,  # "regulation" | "company_report" | "audit" | "policy"
    compliance_year: Optional[int] = None,
    regulatory_scope: Optional[str] = None,
) -> int:
    """
    Ingest a single PDF into the correct ChromaDB collection.
    Returns total chunks upserted.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    logger.info(f"Starting ingestion: {pdf_path.name} (type={document_type})")

    elements = _extract_elements_from_pdf(pdf_path)
    if not elements:
        logger.warning(f"No elements extracted from {pdf_path.name}")
        return 0

    # ── Build LangChain Documents ──────────────────────────────────
    docs: list[Document] = []
    for el in elements:
        raw_text = el["text"].strip()
        if len(raw_text) < 30:
            continue

        # Auto-detect metadata when not supplied
        year = compliance_year or _detect_year(raw_text)
        scope = regulatory_scope or _detect_scope(raw_text)

        el_type = el.get("type", "narrativetext")
        # Normalise element type
        if "table" in el_type:
            elem_label = "table"
        elif "title" in el_type:
            elem_label = "title"
        elif "list" in el_type:
            elem_label = "list_item"
        else:
            elem_label = "text"

        metadata = {
            "source_file": pdf_path.name,
            "page_number": el.get("page_number"),
            "element_type": elem_label,
            "document_type": document_type,
            "compliance_year": year,
            "regulatory_scope": scope,
        }

        # Tables are kept as single chunks; text is split
        if elem_label == "table":
            docs.append(Document(page_content=raw_text, metadata=metadata))
        else:
            chunks = _SPLITTER.split_text(raw_text)
            for chunk in chunks:
                docs.append(Document(page_content=chunk, metadata=metadata))

    if not docs:
        logger.warning(f"No valid chunks from {pdf_path.name}")
        return 0

    # ── Route to correct collection ───────────────────────────────
    collection = (
        settings.regulations_collection
        if document_type == "regulation"
        else settings.company_reports_collection
    )

    return upsert_documents(docs, collection)


# ── Batch Ingestion ───────────────────────────────────────────────────

def ingest_directory(
    directory: Path,
    document_type: str,
    compliance_year: Optional[int] = None,
) -> dict[str, int]:
    """
    Ingest all PDFs in a directory.
    Returns {filename: chunk_count}.
    """
    directory = Path(directory)
    results: dict[str, int] = {}

    pdf_files = list(directory.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in {directory}")
        return results

    for pdf in pdf_files:
        try:
            count = ingest_pdf(pdf, document_type, compliance_year)
            results[pdf.name] = count
        except Exception as e:
            logger.error(f"Failed to ingest {pdf.name}: {e}")
            results[pdf.name] = 0

    return results
