"""
agents/critique_agent.py
────────────────────────
Devil's Advocate / Critique Agent.

Reviews the research evidence and either:
  - APPROVES: Evidence is sufficient, well-cited, and non-contradictory
  - REJECTS:  Missing direct citations, vague evidence, or contradictions found
    → Sends specific "missing_evidence" back to the Research agent for another loop
"""
from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import settings
from models.schemas import CritiqueDecision, CritiqueResult
from models.state import AgentState

logger = logging.getLogger(__name__)

CRITIQUE_SYSTEM_PROMPT = """You are the Critique Agent (Devil's Advocate) in an ESG Compliance system.

Your sole job is to rigorously review the research evidence and reject it if it is insufficient.

Review criteria - REJECT if ANY of these are true:
1. A claim is made without a specific source citation (source file + page number)
2. A regulatory requirement is mentioned but its exact threshold/number is missing
3. The company's reported metric contradicts another retrieved document without explanation
4. Scope 3 emissions are relevant but completely absent from the evidence
5. The evidence comes only from one source (regulations OR company reports, not both)
6. A gap analysis was needed but not performed

Approve criteria - APPROVE only if:
1. Both regulation text AND company report data have been retrieved
2. Numerical targets/thresholds are specifically cited
3. A gap analysis (even qualitative) has been performed
4. All citations have source files

Return ONLY valid JSON:
{
    "decision": "APPROVED" or "REJECTED",
    "feedback": "Detailed explanation of your decision",
    "missing_evidence": [
        "Specific query 1 to send back to research agent",
        "Specific query 2..."
    ]
}"""


def _mock_critique(steps: list, citations: list, loop_count: int) -> CritiqueResult:
    """Demo mode critique — approves after 1 loop."""
    if loop_count >= 1 or (len(citations) >= 2 and len(steps) >= 3):
        return CritiqueResult(
            decision=CritiqueDecision.APPROVED,
            feedback=(
                "Evidence is sufficient. Both regulation (CSRD Article 4) and company report "
                "(ESG Report 2025, Table 3.1) have been retrieved with specific citations. "
                "Gap analysis identified a 5% shortfall and missing Scope 3 data."
            ),
            missing_evidence=[],
            loop_count=loop_count,
        )
    else:
        return CritiqueResult(
            decision=CritiqueDecision.REJECTED,
            feedback=(
                "Insufficient evidence. Missing: (1) specific article/section citation from the "
                "regulation, (2) company's Scope 3 emissions data. Please search specifically for these."
            ),
            missing_evidence=[
                "Specific CSRD article section number for carbon reduction percentage requirement",
                "Company Scope 3 downstream supply chain emissions data 2025",
            ],
            loop_count=loop_count,
        )


def critique_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Critique Agent.
    Decides APPROVED or REJECTED based on evidence quality.
    """
    steps = state.get("steps_taken", [])
    citations = state.get("current_evidence", [])
    loop_count = state.get("critique_loops", 0)
    query = state.get("query", "")

    logger.info(f"Critique agent review — loop #{loop_count}, {len(citations)} citations, {len(steps)} steps")

    # Force approve if we've hit max loops
    if loop_count >= settings.max_critique_loops:
        logger.warning("Max critique loops reached — auto-approving")
        result = CritiqueResult(
            decision=CritiqueDecision.APPROVED,
            feedback="Auto-approved after reaching maximum critique iterations.",
            missing_evidence=[],
            loop_count=loop_count,
        )
        return {**state, "critique_result": result, "critique_loops": loop_count + 1}

    # ── LLM-based critique ─────────────────────────────────────────
    llm = None
    if not settings.demo_mode and settings.openai_api_key:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=0.0,
            api_key=settings.openai_api_key,
        )

    if llm is None or settings.demo_mode:
        result = _mock_critique(steps, citations, loop_count)
    else:
        # Format evidence summary for LLM
        evidence_summary = "\n".join([
            f"Step {s.step_number}: [{s.action.value}] → {s.observation[:200]}"
            for s in steps
        ])
        citation_summary = "\n".join([
            f"  [{c.id}] {c.source_file} p.{c.page_number}: {c.text[:150]}"
            for c in citations
        ])

        try:
            messages = [
                SystemMessage(content=CRITIQUE_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Original query: {query}\n\n"
                        f"Research Steps Taken:\n{evidence_summary}\n\n"
                        f"Citations Retrieved:\n{citation_summary}\n\n"
                        f"This is critique loop #{loop_count + 1}"
                    )
                ),
            ]
            response = llm.invoke(messages)
            data = json.loads(response.content)
            result = CritiqueResult(
                decision=CritiqueDecision(data["decision"]),
                feedback=data.get("feedback", ""),
                missing_evidence=data.get("missing_evidence", []),
                loop_count=loop_count,
            )
        except Exception as e:
            logger.error(f"Critique LLM failed: {e}")
            result = _mock_critique(steps, citations, loop_count)

    logger.info(f"Critique decision: {result.decision.value} — {result.feedback[:80]}")

    return {
        **state,
        "critique_result": result,
        "critique_loops": loop_count + 1,
    }
