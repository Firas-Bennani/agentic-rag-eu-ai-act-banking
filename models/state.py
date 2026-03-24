"""
models/state.py
───────────────
LangGraph AgentState TypedDict.
This flows through every node in the state machine.
"""
from __future__ import annotations

from typing import Optional
from typing_extensions import TypedDict

from models.schemas import (
    Citation,
    ComplianceReport,
    ComplianceStatus,
    CritiqueResult,
    ReasoningStep,
)


class AgentState(TypedDict, total=False):
    # ── Input ──────────────────────────────────────────────────────────
    query: str
    """The original compliance question from the user."""

    # ── Router Output ─────────────────────────────────────────────────
    sub_tasks: list[str]
    """Ordered list of sub-queries the router decomposed the question into."""
    regulation_codes: list[str]
    """Matched regulation codes (e.g. ['CSRD', 'EU_CARBON_2026'])."""
    current_sub_task_index: int
    """Index into sub_tasks currently being processed."""

    # ── Research Agent State ───────────────────────────────────────────
    steps_taken: list[ReasoningStep]
    """Accumulated ReAct reasoning steps."""
    current_evidence: list[Citation]
    """All citations gathered so far."""
    research_iteration: int
    """Counter for research loop guard."""

    # ── Critique State ─────────────────────────────────────────────────
    critique_result: Optional[CritiqueResult]
    critique_loops: int

    # ── Provisional Verdict ────────────────────────────────────────────
    compliance_status: str
    """COMPLIANT | NON_COMPLIANT | INSUFFICIENT_DATA — provisional."""
    confidence_score: float
    key_gap: str
    recommendations: list[str]
    gaps: list[dict]  # serialized GapItem dicts

    # ── HITL Gate ──────────────────────────────────────────────────────
    hitl_approved: bool
    hitl_comment: str
    hitl_pending: bool
    """Set to True when the UI HITL gate is waiting for human input."""

    # ── Final Output ───────────────────────────────────────────────────
    final_report: Optional[ComplianceReport]
    error: Optional[str]
