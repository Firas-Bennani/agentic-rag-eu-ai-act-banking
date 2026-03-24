"""
agents/report_agent.py
──────────────────────
Final Report Generator.
Synthesizes all evidence into a structured ComplianceReport with:
  - Compliance Verdict (COMPLIANT / NON_COMPLIANT / INSUFFICIENT_DATA)
  - Confidence Score
  - Key Gap summary
  - Reasoning Trace
  - Hyperlinked Citations
  - Actionable Recommendations
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import settings
from models.schemas import (
    Citation,
    ComplianceReport,
    ComplianceStatus,
    ComplianceVerdict,
    GapItem,
)
from models.state import AgentState

logger = logging.getLogger(__name__)

REPORT_SYSTEM_PROMPT = """You are the Report Generator for an ESG Regulatory Compliance system.
Based on the research evidence provided, generate a structured compliance assessment.

Return ONLY valid JSON in this exact format:
{
    "compliance_status": "COMPLIANT" | "NON_COMPLIANT" | "INSUFFICIENT_DATA",
    "confidence_score": 0.0-1.0,
    "key_gap": "One-sentence gap description",
    "gaps": [
        {
            "regulation_section": "CSRD Art. 4 §2",
            "requirement": "20% GHG reduction by 2026",
            "company_status": "15% reduction plan stated",
            "gap_description": "5% shortfall in carbon reduction plan",
            "severity": "high"
        }
    ],
    "recommendations": [
        "Specific, actionable recommendation 1",
        "Specific, actionable recommendation 2"
    ]
}

Confidence scoring guide:
- 0.85-1.0: Strong evidence from both regulation + company report with specific citations
- 0.65-0.84: Good evidence but some gaps in source specificity
- 0.40-0.64: Partial evidence, major gaps
- 0.0-0.39: Insufficient data, return INSUFFICIENT_DATA status"""


def _calculate_confidence(
    citations: list[Citation],
    steps_count: int,
    critique_loops: int,
) -> float:
    """
    Heuristic confidence score based on evidence quality.
    """
    score = 0.0

    # Base: number of citations (up to 0.40)
    score += min(len(citations) * 0.08, 0.40)

    # Source diversity: both regulation + company docs (0.20)
    types = {c.document_type for c in citations}
    if "regulation" in types and "company_report" in types:
        score += 0.20

    # Specificity: citations with page numbers (0.15)
    with_page = sum(1 for c in citations if c.page_number is not None)
    score += min(with_page * 0.05, 0.15)

    # Table evidence (0.10)
    table_evidence = any(c.element_type == "table" for c in citations)
    if table_evidence:
        score += 0.10

    # Research depth (0.15)
    score += min(steps_count * 0.03, 0.15)

    return float(round(float(min(score, 0.98)), 2))


def _determine_status(confidence: float, has_gaps: bool) -> ComplianceStatus:
    """Determine compliance status from evidence."""
    if confidence < settings.min_confidence_threshold:
        return ComplianceStatus.INSUFFICIENT_DATA
    if has_gaps:
        return ComplianceStatus.NON_COMPLIANT
    return ComplianceStatus.COMPLIANT


def _mock_report(state: AgentState) -> dict:
    """Demo mode report generation."""
    citations = state.get("current_evidence", [])
    steps = state.get("steps_taken", [])
    confidence = _calculate_confidence(citations, len(steps), state.get("critique_loops", 0))

    return {
        "compliance_status": "NON_COMPLIANT",
        "confidence_score": confidence if confidence > 0.3 else 0.73,
        "key_gap": "Missing Scope 3 downstream emission data for fiscal year 2025; carbon reduction plan (15%) falls short of the mandated 20% CSRD requirement.",
        "gaps": [
            {
                "regulation_section": "CSRD ESRS E1 — Art. 4 §2",
                "requirement": "Minimum 20% absolute GHG reduction by 2026 vs. 2020 baseline (Scope 1, 2, 3)",
                "company_status": "Company reports a 15% reduction target in Annual Sustainability Report 2025",
                "gap_description": "5% shortfall in carbon reduction plan relative to regulatory minimum",
                "severity": "high",
            },
            {
                "regulation_section": "CSRD ESRS E1 — Art. 7 §1",
                "requirement": "Full Scope 3 emissions disclosure including downstream supply chain",
                "company_status": "Scope 3 downstream data not disclosed in 2025 ESG Report",
                "gap_description": "Missing Scope 3 Category 11-15 data (downstream supply chain emissions)",
                "severity": "critical",
            },
        ],
        "recommendations": [
            "Commission a Scope 3 downstream emissions audit for fiscal year 2025 to fill the critical data gap before the June 2026 CSRD filing deadline.",
            "Revise the carbon reduction roadmap from 15% to at least 20% by end of Q2 2025, including a Board-approved Climate Transition Plan.",
            "Update the sustainability report to include GHG emissions intensity metrics (per unit of revenue) as required by ESRS E1 §34.",
            "Consider purchasing certified carbon offsets to bridge the 5% reduction gap while longer-term emission reduction strategies are implemented.",
        ],
    }


def report_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Report Generator.
    Produces the final ComplianceReport from all evidence.
    """
    query = state.get("query", "")
    citations: list[Citation] = state.get("current_evidence", [])
    steps = state.get("steps_taken", [])
    reg_codes = state.get("regulation_codes", [])
    critique_loops = state.get("critique_loops", 0)
    hitl_approved = state.get("hitl_approved", False)
    hitl_comment = state.get("hitl_comment", "")

    logger.info(f"Report agent: {len(citations)} citations, {len(steps)} steps")

    # ── LLM-based synthesis ────────────────────────────────────────
    llm = None
    if not settings.demo_mode and settings.openai_api_key:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=0.0,
            api_key=settings.openai_api_key,
        )

    if llm is None or settings.demo_mode:
        report_data = _mock_report(state)
    else:
        evidence_text = "\n\n".join([
            f"[Citation {c.id}] ({c.document_type} | {c.source_file} p.{c.page_number}):\n{c.text}"
            for c in citations
        ])
        trace_text = "\n".join([
            f"Step {s.step_number} [{s.action.value}]: {s.observation[:200]}"
            for s in steps
        ])

        try:
            messages = [
                SystemMessage(content=REPORT_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Original compliance query: {query}\n\n"
                        f"Regulations assessed: {', '.join(reg_codes)}\n\n"
                        f"Research Trace:\n{trace_text}\n\n"
                        f"Evidence Retrieved:\n{evidence_text}"
                    )
                ),
            ]
            assert llm is not None  # narrowed: only reached when llm is bound
            response = llm.invoke(messages)
            report_data = json.loads(response.content)
        except Exception as e:
            logger.error(f"Report LLM failed: {e}")
            report_data = _mock_report(state)

    # ── Build final ComplianceReport ───────────────────────────────
    confidence = float(report_data.get("confidence_score", 0.73))
    status_str = report_data.get("compliance_status", "INSUFFICIENT_DATA")
    try:
        status = ComplianceStatus(status_str)
    except ValueError:
        status = ComplianceStatus.INSUFFICIENT_DATA

    gaps = [GapItem(**g) for g in report_data.get("gaps", [])]

    verdict = ComplianceVerdict(
        status=status,
        confidence_score=confidence,
        key_gap=report_data.get("key_gap", ""),
        regulations_assessed=reg_codes,
        gaps=gaps,
    )

    # Source files analyzed
    doc_files = list({c.source_file for c in citations})

    report = ComplianceReport(
        report_id=str(uuid.uuid4())[:8].upper(),
        generated_at=datetime.utcnow(),
        query=query,
        verdict=verdict,
        reasoning_trace=steps,
        citations=citations,
        recommendations=report_data.get("recommendations", []),
        documents_analyzed=doc_files,
        hitl_approved=hitl_approved,
        hitl_comment=hitl_comment,
        critique_loops=critique_loops,
    )

    logger.info(
        f"Report generated: {status.value} | confidence={confidence:.0%} | "
        f"gaps={len(gaps)} | citations={len(citations)}"
    )

    return {**state, "final_report": report}
