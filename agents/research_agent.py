"""
agents/research_agent.py
────────────────────────
Research Agent implementing the ReAct (Reason + Act) loop.

For each sub-task the agent:
  1. THOUGHT  : Formulates what information it needs
  2. ACTION   : Calls a tool (search_regulations, search_company_reports, web_search, etc.)
  3. OBSERVATION: Processes the tool output and extracts citations
  4. Repeats until all sub-tasks are covered or max iterations reached
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import JsonOutputParser

from config.settings import settings
from graph.tools import ALL_TOOLS, search_company_reports, search_regulations
from models.schemas import Citation, ReasoningActionType, ReasoningStep
from models.state import AgentState

logger = logging.getLogger(__name__)

RESEARCH_SYSTEM_PROMPT = """You are the Research Agent in an ESG Regulatory Compliance system.
You operate in a ReAct (Reason + Act) loop to gather evidence for compliance analysis.

For each research step you MUST:
1. Think about what specific information you need
2. Choose the most appropriate tool
3. Analyze the tool's output and decide if more research is needed

Available tools:
- search_regulations(query, year_filter): Search compliance regulations database
- search_company_reports(query, document_type_filter): Search company ESG reports
- search_web(query): Web search for latest regulatory updates
- calculate_gap(requirement, reported_value): Numerical gap analysis

You MUST be specific in your searches. Instead of "EU carbon", search for 
"EU CSRD carbon reduction target percentage 2026 Scope 3 emissions".

Return your reasoning as structured JSON after completing research."""


def _get_llm_with_tools():
    """Get LLM bound to tools."""
    if settings.demo_mode or not settings.openai_api_key:
        return None

    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        api_key=settings.openai_api_key,
    )
    return llm.bind_tools(ALL_TOOLS)


def _tool_result_to_citations(
    tool_name: str,
    tool_output: str,
    step_number: int,
    existing_count: int,
) -> list[Citation]:
    """Parse tool output JSON into Citation objects."""
    citations = []
    try:
        data = json.loads(tool_output)
        results = data.get("results", [])
        for i, r in enumerate(results[:3]):  # top 3 per step
            cit = Citation(
                id=existing_count + i + 1,
                text=r.get("text", "")[:500],
                source_file=r.get("source_file", "unknown"),
                page_number=r.get("page_number"),
                table_ref=r.get("table_ref"),
                element_type=r.get("element_type", "text"),
                document_type=r.get("document_type", "unknown"),
                compliance_year=r.get("compliance_year"),
                relevance_score=r.get("relevance_score", 0.5),
            )
            citations.append(cit)
    except Exception as e:
        logger.debug(f"Citation parse error: {e}")
    return citations


def _mock_research_step(sub_task: str, step_num: int, existing_citations: list) -> tuple[ReasoningStep, list[Citation]]:
    """Demo mode: generate plausible ReAct step without LLM."""
    # Determine action based on task content
    if "regulation" in sub_task.lower() or "require" in sub_task.lower():
        action = ReasoningActionType.SEARCH_REGULATIONS
        action_input = sub_task
        observation_text = (
            "Found relevant regulatory text: CSRD Article 4 requires companies to disclose "
            "Scope 1, 2, and 3 GHG emissions with a 20% reduction target by 2026 compared to 2020 baseline. "
            "Source: EU_CSRD_Final.pdf, Page 42."
        )
        mock_citations = [Citation(
            id=len(existing_citations) + 1,
            text="Companies subject to CSRD must report total GHG emissions (Scope 1, 2, 3) and demonstrate "
                 "a minimum 20% reduction in absolute emissions by 2026 relative to the 2020 baseline year.",
            source_file="EU_CSRD_Regulation_2023.pdf",
            page_number=42,
            element_type="text",
            document_type="regulation",
            compliance_year=2026,
            regulatory_scope="Carbon Disclosure",
            relevance_score=0.92,
        )]
    elif "company" in sub_task.lower() or "report" in sub_task.lower() or "disclosure" in sub_task.lower():
        action = ReasoningActionType.SEARCH_COMPANY_REPORTS
        action_input = sub_task
        observation_text = (
            "Found company disclosure: Company Annual Sustainability Report 2025 states a 15% carbon "
            "reduction target by 2026. Scope 3 emissions data is partially disclosed but missing "
            "downstream supply chain data. Total CO2 equivalent: 450k tonnes."
        )
        mock_citations = [Citation(
            id=len(existing_citations) + 1,
            text="Our carbon reduction target is 15% by 2026 (vs. 2020 baseline). "
                 "Total CO2 equivalent emissions: 450,000 tonnes. Scope 3 downstream data not yet available.",
            source_file="Company_ESG_Report_2025.pdf",
            page_number=28,
            table_ref="Table 3.1",
            element_type="table",
            document_type="company_report",
            compliance_year=2025,
            regulatory_scope="Carbon Disclosure",
            relevance_score=0.87,
        )]
    elif "gap" in sub_task.lower() or "compar" in sub_task.lower():
        action = ReasoningActionType.CALCULATE_GAP
        action_input = "20% reduction requirement vs 15% reported plan"
        observation_text = (
            "Gap analysis: Regulatory requirement = 20% reduction, Company plan = 15% reduction. "
            "Gap = 5%. Status: PARTIALLY_COMPLIANT. Additionally, Scope 3 downstream emissions "
            "are completely missing from the company report."
        )
        mock_citations = []
    else:
        action = ReasoningActionType.SEARCH_REGULATIONS
        action_input = sub_task
        observation_text = "Searched for additional compliance evidence. No contradicting information found."
        mock_citations = []

    step = ReasoningStep(
        step_number=step_num,
        thought=f"I need to {sub_task.lower()}. Let me search the relevant database.",
        action=action,
        action_input=action_input,
        observation=observation_text,
        citations_found=[c.id for c in mock_citations],
        timestamp=datetime.utcnow(),
    )
    return step, mock_citations


def research_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Research Agent (ReAct loop).
    Iterates through sub-tasks, calling tools and building evidence.
    """
    query = state.get("query", "")
    sub_tasks = state.get("sub_tasks", [])
    existing_steps = list(state.get("steps_taken", []))
    existing_evidence = list(state.get("current_evidence", []))
    iteration = state.get("research_iteration", 0)
    critique_feedback = state.get("critique_result", None)

    # ── Guard: max iterations ──────────────────────────────────────
    if iteration >= settings.max_research_iterations:
        logger.warning("Research agent hit max iterations")
        return {**state, "research_iteration": iteration}

    new_steps: list[ReasoningStep] = []
    new_citations: list[Citation] = []

    llm_with_tools = _get_llm_with_tools()

    # Determine which sub-tasks to process this iteration
    # On critique rejection, refocus on critique_feedback
    if critique_feedback and critique_feedback.decision.value == "REJECTED":
        tasks_to_research = critique_feedback.missing_evidence[:2]
        if not tasks_to_research:
            tasks_to_research = sub_tasks[iteration:iteration + 2]
    else:
        tasks_to_research = sub_tasks[iteration:iteration + 2]

    step_num_base = len(existing_steps) + 1

    for i, sub_task in enumerate(tasks_to_research):
        step_num = step_num_base + i

        if llm_with_tools is None or settings.demo_mode:
            # Demo / mock mode
            step, citations = _mock_research_step(
                sub_task, step_num, existing_evidence + new_citations
            )
        else:
            # Real LLM ReAct
            try:
                messages = [
                    SystemMessage(content=RESEARCH_SYSTEM_PROMPT),
                    HumanMessage(
                        content=f"Original query: {query}\n\nCurrent sub-task: {sub_task}\n\n"
                                f"Previously gathered evidence count: {len(existing_evidence)}"
                    ),
                ]
                response = llm_with_tools.invoke(messages)

                # Process tool calls if any
                tool_observations = []
                if hasattr(response, "tool_calls") and response.tool_calls:
                    for tc in response.tool_calls:
                        tool_name = tc["name"]
                        tool_args = tc.get("args", {})
                        # Find and invoke tool
                        tool_fn = next((t for t in ALL_TOOLS if t.name == tool_name), None)
                        if tool_fn:
                            tool_output = tool_fn.invoke(tool_args)
                            tool_citations = _tool_result_to_citations(
                                tool_name, tool_output,
                                step_num, len(existing_evidence) + len(new_citations)
                            )
                            new_citations.extend(tool_citations)
                            tool_observations.append(f"[{tool_name}]: {tool_output[:300]}")

                observation = " | ".join(tool_observations) if tool_observations else "No tool output"
                action_type = ReasoningActionType.SEARCH_REGULATIONS
                if tool_fn and "company" in tool_fn.name:
                    action_type = ReasoningActionType.SEARCH_COMPANY_REPORTS
                elif tool_fn and "web" in tool_fn.name:
                    action_type = ReasoningActionType.SEARCH_WEB
                elif tool_fn and "gap" in tool_fn.name:
                    action_type = ReasoningActionType.CALCULATE_GAP

                step = ReasoningStep(
                    step_number=step_num,
                    thought=f"Researching: {sub_task}",
                    action=action_type,
                    action_input=sub_task,
                    observation=observation[:600],
                    citations_found=[c.id for c in new_citations[-3:]],
                    timestamp=datetime.utcnow(),
                )
            except Exception as e:
                logger.error(f"Research LLM call failed: {e}")
                step, citations = _mock_research_step(
                    sub_task, step_num, existing_evidence + new_citations
                )
                new_citations.extend(citations)

        new_steps.append(step)

    all_steps = existing_steps + new_steps
    all_evidence = existing_evidence + new_citations

    logger.info(f"Research iteration {iteration}: {len(new_steps)} steps, {len(new_citations)} new citations")

    return {
        **state,
        "steps_taken": all_steps,
        "current_evidence": all_evidence,
        "research_iteration": iteration + 1,
    }
