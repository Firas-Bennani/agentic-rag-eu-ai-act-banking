"""
utils/document_loader.py
────────────────────────
CLI-friendly orchestrator for the ingestion pipeline.
Scans sample_docs/regulations/ and sample_docs/company_reports/
and runs the ingestion agent on all PDFs found.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.progress import track

from config.settings import settings
from agents.ingestion_agent import ingest_directory, ingest_pdf

console = Console()
logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")


def run_ingestion(
    regulations_dir: Path | None = None,
    company_dir: Path | None = None,
) -> dict:
    """
    Run ingestion on both directories and return a summary.
    """
    regs_dir = regulations_dir or settings.regulations_dir
    comp_dir = company_dir or settings.company_reports_dir

    console.print(
        "\n[bold cyan]🔄 ESG Ingestion Pipeline Starting...[/bold cyan]\n",
    )

    reg_results: dict[str, int] = {}
    comp_results: dict[str, int] = {}
    total_chunks: int = 0

    # ── Regulations ────────────────────────────────────────────────
    if regs_dir.exists():
        console.print(f"[yellow]📂 Regulations directory:[/yellow] {regs_dir}")
        reg_results = ingest_directory(regs_dir, document_type="regulation")
    else:
        console.print(f"[red]⚠ Regulations dir not found: {regs_dir}[/red]")

    # ── Company Reports ────────────────────────────────────────────
    if comp_dir.exists():
        console.print(f"[yellow]📂 Company Reports directory:[/yellow] {comp_dir}")
        comp_results = ingest_directory(comp_dir, document_type="company_report")
    else:
        console.print(f"[red]⚠ Company reports dir not found: {comp_dir}[/red]")

    # ── Summary table ──────────────────────────────────────────────
    all_counts: dict[str, int] = {**reg_results, **comp_results}
    total_chunks = sum(all_counts.values())

    table = Table(title="Ingestion Summary", show_header=True)
    table.add_column("Document", style="cyan")
    table.add_column("Type", style="magenta")
    table.add_column("Chunks", justify="right", style="green")

    for fname, count in reg_results.items():
        table.add_row(fname, "regulation", str(count))
    for fname, count in comp_results.items():
        table.add_row(fname, "company_report", str(count))


    console.print(table)
    console.print(
        f"\n[bold green]✅ Total chunks indexed: {total_chunks}[/bold green]\n"
    )
    return {
        "regulations": reg_results,
        "company_reports": comp_results,
        "total_chunks": total_chunks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ESG Agentic RAG — Document Loader")
    parser.add_argument(
        "--regulations_dir",
        type=Path,
        default=None,
        help="Path to regulations PDF directory",
    )
    parser.add_argument(
        "--company_dir",
        type=Path,
        default=None,
        help="Path to company reports PDF directory",
    )
    args = parser.parse_args()
    run_ingestion(args.regulations_dir, args.company_dir)
