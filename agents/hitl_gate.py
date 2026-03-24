"""
agents/hitl_gate.py
───────────────────
Human-in-the-Loop (HITL) Gate node.

In CLI mode: pauses execution and prompts the compliance officer
In Streamlit UI mode: sets a 'hitl_pending' flag in state so the
UI can render the approve/reject buttons.
"""
from __future__ import annotations

import logging

from rich.console import Console
from rich.panel import Panel

from models.schemas import CritiqueDecision
from models.state import AgentState

logger = logging.getLogger(__name__)
console = Console()


def hitl_gate_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Human-in-the-Loop gate.

    In CLI mode (no Streamlit context): prompts for human input.
    In Streamlit mode: the UI sets hitl_approved via session_state
    before re-running the graph — so we check that flag here.
    """
    # If already approved via UI session_state override
    if state.get("hitl_approved"):
        logger.info("HITL: already approved (from UI or previous approval)")
        return {**state, "hitl_pending": False}

    # ── Streamlit detection ────────────────────────────────────────
    try:
        import streamlit as st
        # If we're in a Streamlit session, signal pending and let the UI handle it
        # The UI will inject hitl_approved=True when the button is clicked
        logger.info("HITL: Streamlit mode — setting hitl_pending=True for UI gate")
        return {**state, "hitl_pending": True, "hitl_approved": False}
    except ImportError:
        pass

    # ── CLI mode ───────────────────────────────────────────────────
    steps = state.get("steps_taken", [])
    evidence = state.get("current_evidence", [])

    console.print("\n")
    console.print(Panel(
        f"[bold yellow]⚠ COMPLIANCE OFFICER REVIEW REQUIRED[/bold yellow]\n\n"
        f"Query: [cyan]{state.get('query', 'N/A')}[/cyan]\n"
        f"Research steps completed: [green]{len(steps)}[/green]\n"
        f"Evidence citations: [green]{len(evidence)}[/green]\n\n"
        f"[bold]Reasoning Trace Preview:[/bold]\n" +
        "\n".join(
            f"  Step {s.step_number}: {s.thought[:80]}..."
            for s in steps[:3]
        ),
        title="🔍 Human-in-the-Loop Gate",
        border_style="yellow",
    ))

    console.print("\n[bold]Please review the reasoning trace above.[/bold]")
    console.print("Type [green]A[/green] to Approve and generate the report.")
    console.print("Type [red]R[/red] to Reject and add a comment for the research agent.\n")

    while True:
        choice = input("Your decision [A/R]: ").strip().upper()
        if choice == "A":
            comment = input("Optional approval note (press Enter to skip): ").strip()
            console.print("[bold green]✅ Approved — generating compliance report...[/bold green]\n")
            return {
                **state,
                "hitl_approved": True,
                "hitl_comment": comment,
                "hitl_pending": False,
            }
        elif choice == "R":
            comment = input("Rejection reason / additional instructions: ").strip()
            console.print("[bold red]❌ Rejected — sending back for additional research...[/bold red]\n")
            return {
                **state,
                "hitl_approved": False,
                "hitl_comment": comment,
                "hitl_pending": False,
            }
        else:
            console.print("[yellow]Please enter A or R[/yellow]")
