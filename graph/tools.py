"""
graph/tools.py
──────────────
LangChain tools available to the Research Agent.
Each function is decorated with @tool so LangChain can bind it
to the ReAct agent's tool-calling loop.
"""
from __future__ import annotations

import json
import logging
from typing import Optional

from langchain_core.tools import tool

from config.settings import settings
from utils.vector_store import similarity_search_with_score

logger = logging.getLogger(__name__)

# ── 1. Search Regulation Documents ───────────────────────────────────

@tool
def search_regulations(query: str, year_filter: Optional[int] = None) -> str:
    """
    Search the ESG regulations vector database for relevant regulatory text.
    Use this to find specific articles, sections, and requirements from EU/global regulations.

    Args:
        query:       Natural language search query, e.g. 'EU carbon disclosure Scope 3 2026'
        year_filter: Optional integer year to filter results (e.g. 2026)

    Returns:
        JSON string with list of matching regulation snippets and their sources.
    """
    metadata_filter: dict[str, object] = {"document_type": "regulation"}
    if year_filter:
        metadata_filter["compliance_year"] = year_filter

    results = similarity_search_with_score(
        query=query,
        collection_name=settings.regulations_collection,
        k=settings.retrieval_top_k,
        metadata_filter={"document_type": "regulation"} if not year_filter else None,
    )

    if not results:
        return json.dumps({"results": [], "message": "No regulation documents found. Please ingest regulation PDFs first."})

    output = []
    for doc, score in results:
        m = doc.metadata
        output.append({
            "text": doc.page_content[:600],
            "source_file": m.get("source_file", "unknown"),
            "page_number": m.get("page_number"),
            "element_type": m.get("element_type", "text"),
            "document_type": "regulation",
            "compliance_year": m.get("compliance_year"),
            "regulatory_scope": m.get("regulatory_scope"),
            "relevance_score": round(1 - score, 3),  # chroma returns distance
        })

    return json.dumps({"results": output, "count": len(output)}, ensure_ascii=False)


# ── 2. Search Company Reports ─────────────────────────────────────────

@tool
def search_company_reports(query: str, document_type_filter: Optional[str] = None) -> str:
    """
    Search the company ESG/CSR reports vector database.
    Use this to find specific metrics, targets, and disclosures from company documents.

    Args:
        query:                Natural language search query
        document_type_filter: Optional filter: 'company_report' | 'audit' | 'policy'

    Returns:
        JSON string with matching company report snippets and their sources.
    """
    metadata_filter = None
    if document_type_filter:
        metadata_filter = {"document_type": document_type_filter}

    results = similarity_search_with_score(
        query=query,
        collection_name=settings.company_reports_collection,
        k=settings.retrieval_top_k,
        metadata_filter=metadata_filter,
    )

    if not results:
        return json.dumps({"results": [], "message": "No company reports found. Please ingest company PDF documents first."})

    output = []
    for doc, score in results:
        m = doc.metadata
        output.append({
            "text": doc.page_content[:600],
            "source_file": m.get("source_file", "unknown"),
            "page_number": m.get("page_number"),
            "element_type": m.get("element_type", "text"),
            "document_type": m.get("document_type", "company_report"),
            "compliance_year": m.get("compliance_year"),
            "regulatory_scope": m.get("regulatory_scope"),
            "relevance_score": round(1 - score, 3),
        })

    return json.dumps({"results": output, "count": len(output)}, ensure_ascii=False)


# ── 3. Web Search (Tavily) ────────────────────────────────────────────

@tool
def search_web(query: str) -> str:
    """
    Search the internet for the latest ESG regulation updates, news, or clarifications.
    Use this when the vector database does not have sufficient information.

    Args:
        query: Search query string

    Returns:
        JSON string with web search results.
    """
    tavily_key = settings.tavily_api_key
    if not tavily_key:
        return json.dumps({
            "results": [],
            "message": "Web search unavailable: TAVILY_API_KEY not set. Set it in .env to enable web search.",
        })

    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=tavily_key)
        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=4,
            include_domains=["eur-lex.europa.eu", "esma.europa.eu", "sec.gov", "gri.org"],
        )
        results = [
            {
                "title": r.get("title"),
                "url": r.get("url"),
                "content": r.get("content", "")[:400],
                "score": r.get("score"),
            }
            for r in response.get("results", [])
        ]
        return json.dumps({"results": results, "count": len(results)}, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Tavily search failed: {e}")
        return json.dumps({"results": [], "error": str(e)})


# ── 4. Calculate Compliance Gap ───────────────────────────────────────

@tool
def calculate_gap(requirement: str, reported_value: str) -> str:
    """
    Perform a simple gap analysis between a regulatory requirement and reported company value.
    Identifies whether values are compliant, partially compliant, or non-compliant.

    Args:
        requirement:   The regulatory requirement (e.g. '20% reduction by 2026')
        reported_value: The company's reported metric (e.g. '15% reduction plan')

    Returns:
        JSON string with gap analysis result.
    """
    import re

    def extract_number(text: str) -> Optional[float]:
        matches = re.findall(r"(\d+(?:\.\d+)?)\s*%", text)
        return float(matches[0]) if matches else None

    req_num = extract_number(requirement)
    rep_num = extract_number(reported_value)

    if req_num is not None and rep_num is not None:
        gap = req_num - rep_num
        if gap <= 0:
            status = "COMPLIANT"
            summary = f"Company reports {rep_num}% which meets or exceeds the {req_num}% requirement."
        elif gap <= 5:
            status = "PARTIALLY_COMPLIANT"
            summary = f"Gap of {gap:.1f}% — company reports {rep_num}%, requirement is {req_num}%."
        else:
            status = "NON_COMPLIANT"
            summary = f"Significant gap of {gap:.1f}% — company reports {rep_num}%, requirement is {req_num}%."
        return json.dumps({
            "status": status,
            "requirement_value": req_num,
            "reported_value": rep_num,
            "gap": float(round(float(gap), 2)),
            "summary": summary,
        })
    else:
        # Non-numerical gap analysis
        return json.dumps({
            "status": "QUALITATIVE_CHECK_NEEDED",
            "requirement": requirement,
            "reported": reported_value,
            "summary": "Could not extract numerical values. Manual review recommended.",
        })


# ── Tool registry ─────────────────────────────────────────────────────

ALL_TOOLS = [
    search_regulations,
    search_company_reports,
    search_web,
    calculate_gap,
]
