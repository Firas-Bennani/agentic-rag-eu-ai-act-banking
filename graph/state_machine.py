"""
graph/state_machine.py
──────────────────────
LangGraph state machine definition.

Graph topology:
  START → router → research → critique
                       ↑          ↓ REJECTED (loop back)
                   research ← critique
                                  ↓ APPROVED
                              hitl_gate
                                  ↓ hitl_approved=True
                               report → END
                                  ↓ hitl_approved=False
                               research (with HITL feedback)
"""
from __future__ import annotations

import logging
from typing import Literal

from langgraph.graph import END, START, StateGraph

from agents.critique_agent import critique_node
from agents.hitl_gate import hitl_gate_node
from agents.report_agent import report_node
from agents.research_agent import research_node
from agents.router_agent import router_node
from models.schemas import CritiqueDecision
from models.state import AgentState

logger = logging.getLogger(__name__)


# ── Conditional Edge Functions ─────────────────────────────────────────

def should_continue_research(state: AgentState) -> Literal["critique", "research"]:
    """After research: always go to critique for quality check."""
    return "critique"


def critique_decision(state: AgentState) -> Literal["research", "hitl_gate"]:
    """
    After critique:
    - REJECTED → research (for another loop)
    - APPROVED → hitl_gate
    """
    result = state.get("critique_result")
    if result and result.decision == CritiqueDecision.REJECTED:
        critique_loops = state.get("critique_loops", 0)
        if critique_loops < 2:  # honour max loops
            logger.info("Critique: REJECTED → looping back to research")
            return "research"
    logger.info("Critique: APPROVED → proceeding to HITL gate")
    return "hitl_gate"


def hitl_decision(state: AgentState) -> Literal["report", "research"]:
    """
    After HITL gate:
    - hitl_approved=True  → report
    - hitl_approved=False → research (use hitl_comment as additional context)
    - hitl_pending=True   → wait (Streamlit will re-invoke with updated state)
    """
    if state.get("hitl_pending"):
        # In Streamlit mode: graph is interrupted here; UI handles re-entry
        logger.info("HITL: pending — awaiting UI decision")
        return "report"  # Streamlit re-runs graph with hitl_approved injected

    if state.get("hitl_approved"):
        logger.info("HITL: approved → generating report")
        return "report"

    logger.info("HITL: rejected → additional research")
    return "research"


# ── Build Graph ────────────────────────────────────────────────────────

def build_esg_graph() -> StateGraph:
    """Construct and compile the ESG compliance state machine."""

    builder = StateGraph(AgentState)

    # ── Add nodes ──────────────────────────────────────────────────
    builder.add_node("router", router_node)
    builder.add_node("research", research_node)
    builder.add_node("critique", critique_node)
    builder.add_node("hitl_gate", hitl_gate_node)
    builder.add_node("report", report_node)

    # ── Add edges ──────────────────────────────────────────────────
    builder.add_edge(START, "router")
    builder.add_edge("router", "research")

    builder.add_conditional_edges(
        "research",
        should_continue_research,
        {"critique": "critique", "research": "research"},
    )

    builder.add_conditional_edges(
        "critique",
        critique_decision,
        {"research": "research", "hitl_gate": "hitl_gate"},
    )

    builder.add_conditional_edges(
        "hitl_gate",
        hitl_decision,
        {"report": "report", "research": "research"},
    )

    builder.add_edge("report", END)

    return builder.compile()


# ── Convenience runner ─────────────────────────────────────────────────

def run_compliance_check(query: str, hitl_approved: bool = False) -> dict:
    """
    End-to-end compliance check runner.

    Args:
        query:        The compliance question
        hitl_approved: Pre-approve HITL (use True for automated/demo runs)

    Returns:
        The final state dict (access state['final_report'] for the report)
    """
    graph = build_esg_graph()

    initial_state: AgentState = {
        "query": query,
        "sub_tasks": [],
        "regulation_codes": [],
        "current_sub_task_index": 0,
        "steps_taken": [],
        "current_evidence": [],
        "research_iteration": 0,
        "critique_result": None,
        "critique_loops": 0,
        "compliance_status": "",
        "confidence_score": 0.0,
        "key_gap": "",
        "recommendations": [],
        "gaps": [],
        "hitl_approved": hitl_approved,
        "hitl_comment": "",
        "hitl_pending": False,
        "final_report": None,
        "error": None,
    }

    logger.info(f"Starting ESG compliance check: {query[:80]}")
    final_state = graph.invoke(initial_state)
    logger.info("ESG compliance check complete")
    return final_state
