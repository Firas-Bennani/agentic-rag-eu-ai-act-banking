"""
agents/router_agent.py
──────────────────────
Router / Planner agent.
Analyzes the user query, identifies relevant regulations, and
decomposes the question into ordered sub-tasks for the Research agent.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser

from config.regulations import find_regulations
from config.settings import settings
from models.state import AgentState

logger = logging.getLogger(__name__)

ROUTER_SYSTEM_PROMPT = """You are the Router/Planner for an ESG Regulatory Compliance AI system.

Your task is to:
1. Identify the ESG regulations relevant to the user's query
2. Decompose the query into 3-5 ordered research sub-tasks
3. Return a structured JSON plan

The sub-tasks should follow this pattern:
- Sub-task 1: Find the specific regulation text and requirements
- Sub-task 2: Search company reports for relevant metrics/disclosures  
- Sub-task 3: Identify any specific numerical targets or thresholds
- Sub-task 4: Look for gap evidence or discrepancies
- Sub-task 5 (if needed): Check for mitigating factors (offsets, credits, etc.)

Return ONLY valid JSON in this exact format:
{
    "identified_regulations": ["CSRD", "EU_CARBON_2026"],
    "sub_tasks": [
        "Search for specific carbon emission reduction requirements in EU 2026 regulations",
        "Extract company's reported Scope 1, 2, and 3 emissions from annual sustainability report",
        "Find the company's stated carbon reduction targets and timeline",
        "Compare regulatory requirement vs company target to identify gaps",
        "Check if the company mentions carbon offset strategies to bridge any gap"
    ],
    "analysis_focus": "Carbon Disclosure",
    "jurisdiction": "EU"
}"""


def _get_llm():
    """Get the LLM instance based on settings."""
    if settings.demo_mode or not settings.openai_api_key:
        return None  # Will use mock in demo mode

    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        api_key=settings.openai_api_key,
    )


def _mock_router_output(query: str) -> dict:
    """Demo mode: generate a plausible routing plan without an LLM."""
    regs = find_regulations(query)
    reg_codes = [r.code for r in regs[:3]] if regs else ["CSRD"]

    return {
        "identified_regulations": reg_codes,
        "sub_tasks": [
            f"Search for regulatory requirements related to: {query}",
            "Extract company's disclosed ESG metrics from sustainability reports",
            "Identify specific numerical targets and thresholds required",
            "Compare regulatory requirements against company disclosures",
            "Check for compliance gaps or missing data",
        ],
        "analysis_focus": regs[0].scope if regs else "General ESG",
        "jurisdiction": regs[0].jurisdiction if regs else "EU",
    }


def router_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Router/Planner.
    Decomposes the query into sub-tasks and identifies regulations.
    """
    query = state.get("query", "")
    logger.info(f"Router analyzing query: {query[:80]}")

    # ── Use keyword matching to find regulations ───────────────────
    matched_regs = find_regulations(query)
    reg_codes = [r.code for r in matched_regs[:3]]

    # ── LLM-based decomposition or mock ───────────────────────────
    llm = _get_llm()
    if llm is None or settings.demo_mode:
        plan = _mock_router_output(query)
    else:
        try:
            messages = [
                SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=f"User compliance query:\n{query}")
            ]
            response = llm.invoke(messages)
            plan = json.loads(response.content)
        except Exception as e:
            logger.warning(f"Router LLM call failed ({e}), using keyword matching fallback")
            plan = _mock_router_output(query)

    # Merge keyword matches with LLM output
    all_reg_codes = list(dict.fromkeys(
        plan.get("identified_regulations", []) + reg_codes
    ))[:3]

    logger.info(f"Router identified regulations: {all_reg_codes}")
    logger.info(f"Sub-tasks: {plan.get('sub_tasks', [])}")

    return {
        **state,
        "sub_tasks": plan.get("sub_tasks", []),
        "regulation_codes": all_reg_codes,
        "current_sub_task_index": 0,
        "steps_taken": [],
        "current_evidence": [],
        "research_iteration": 0,
        "critique_loops": 0,
        "hitl_approved": False,
        "hitl_pending": False,
    }
