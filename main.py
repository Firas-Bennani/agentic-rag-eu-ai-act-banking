"""
main.py
───────
CLI entry point for the ESG Agentic RAG system.
Usage:
    python main.py --query "Does this company meet the 2026 EU carbon disclosure requirements?"
    python main.py --query "..." --auto-approve
    python main.py --ingest-only
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

from config.settings import settings

console = Console()


def setup_logging():
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def run_ingest():
    """Run the ingestion pipeline only."""
    from utils.document_loader import run_ingestion
    run_ingestion()


def run_query(query: str, auto_approve: bool = False, output_json: bool = False):
    """Run a compliance query through the full agent pipeline."""
    from graph.state_machine import run_compliance_check

    console.print(Panel(
        f"[bold cyan]📋 ESG Compliance Query[/bold cyan]\n\n{query}",
        border_style="cyan",
    ))

    if settings.demo_mode:
        console.print("[yellow]⚙ Running in DEMO MODE (mock LLM responses)[/yellow]\n")

    # Run the graph
    final_state = run_compliance_check(query, hitl_approved=auto_approve)
    report = final_state.get("final_report")

    if not report:
        console.print("[red]❌ No report generated. Check logs for errors.[/red]")
        return

    # ── Print Compliance Verdict ───────────────────────────────────
    status = report.verdict.status.value
    color = {"COMPLIANT": "green", "NON_COMPLIANT": "red", "INSUFFICIENT_DATA": "yellow"}.get(status, "white")

    console.print(Panel(
        f"[bold {color}]{status}[/bold {color}]\n"
        f"Confidence: [bold]{report.verdict.confidence_percentage}[/bold]\n"
        f"Key Gap: {report.verdict.key_gap}",
        title="📊 Compliance Verdict",
        border_style=color,
    ))

    # ── Reasoning Trace ────────────────────────────────────────────
    console.print("\n[bold cyan]🔍 Reasoning Trace[/bold cyan]")
    for step in report.reasoning_trace:
        console.print(f"  [bold]Step {step.step_number}[/bold]: [{step.action.value}]")
        console.print(f"    Thought: {step.thought}")
        console.print(f"    Observation: {step.observation[:150]}...")

    # ── Citations ──────────────────────────────────────────────────
    if report.citations:
        console.print("\n[bold cyan]📎 Citations[/bold cyan]")
        for c in report.citations:
            page = f"p.{c.page_number}" if c.page_number else ""
            table_ref = f", {c.table_ref}" if c.table_ref else ""
            console.print(f"  [{c.id}] {c.source_file} {page}{table_ref}")
            console.print(f"      \"{c.text[:120]}...\"")

    # ── Gap Analysis ───────────────────────────────────────────────
    if report.verdict.gaps:
        console.print("\n[bold red]⚠ Compliance Gaps[/bold red]")
        for gap in report.verdict.gaps:
            severity_color = {"critical": "red", "high": "orange3", "medium": "yellow", "low": "green"}.get(gap.severity, "white")
            console.print(f"  [{gap.severity.upper()}] {gap.regulation_section}")
            console.print(f"    Required: {gap.requirement}")
            console.print(f"    Reported: {gap.company_status}")
            console.print(f"    Gap: [bold {severity_color}]{gap.gap_description}[/bold {severity_color}]")

    # ── Recommendations ────────────────────────────────────────────
    if report.recommendations:
        console.print("\n[bold green]💡 Recommendations[/bold green]")
        for i, rec in enumerate(report.recommendations, 1):
            console.print(f"  {i}. {rec}")

    # ── JSON output ────────────────────────────────────────────────
    if output_json:
        output_path = Path(f"compliance_report_{report.report_id}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report.to_json_output(), f, indent=2, ensure_ascii=False)
        console.print(f"\n[dim]JSON report saved to: {output_path}[/dim]")

    console.print(f"\n[dim]Report ID: {report.report_id} | Generated: {report.generated_at.strftime('%Y-%m-%d %H:%M UTC')}[/dim]")


def main():
    setup_logging()
    parser = argparse.ArgumentParser(
        description="ESG Agentic RAG — Regulatory Compliance Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --query "Does this company meet the 2026 EU carbon disclosure requirements?"
  python main.py --query "Does our supply chain audit meet EU Forced Labor regulations?" --auto-approve
  python main.py --ingest-only
  python main.py --query "..." --json --demo
        """,
    )
    parser.add_argument("--query", "-q", type=str, help="Compliance question to analyze")
    parser.add_argument("--auto-approve", "-a", action="store_true", help="Auto-approve HITL gate (skip human review)")
    parser.add_argument("--ingest-only", "-i", action="store_true", help="Run ingestion pipeline only")
    parser.add_argument("--json", "-j", action="store_true", help="Save output as JSON file")
    parser.add_argument("--demo", "-d", action="store_true", help="Run in demo mode (no LLM API key required)")

    args = parser.parse_args()

    if args.demo:
        import os
        os.environ["DEMO_MODE"] = "true"
        settings.demo_mode = True

    if args.ingest_only:
        run_ingest()
        return

    if not args.query:
        parser.print_help()
        console.print("\n[yellow]Tip: Use --demo flag to run without an API key.[/yellow]")
        console.print("Example: python main.py --query \"Does this company meet EU carbon requirements?\" --demo --auto-approve\n")
        sys.exit(0)

    run_query(args.query, auto_approve=args.auto_approve, output_json=args.json)


if __name__ == "__main__":
    main()
