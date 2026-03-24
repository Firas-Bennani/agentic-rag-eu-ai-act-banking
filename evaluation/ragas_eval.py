"""
evaluation/ragas_eval.py
────────────────────────
Ragas-based evaluation of the ESG Agentic RAG system.
Computes: Context Precision, Faithfulness, Answer Relevancy

Usage:
    python -m evaluation.ragas_eval
    python -m evaluation.ragas_eval --sample 3   # run on first 3 questions only
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


def load_golden_dataset(path: Path | None = None) -> list[dict]:
    dataset_path = path or Path(__file__).parent / "golden_dataset.json"
    with open(dataset_path, encoding="utf-8") as f:
        return json.load(f)


def run_evaluation(sample_size: int | None = None) -> dict:
    """
    Run the full evaluation pipeline.
    Returns evaluation metrics dict.
    """
    from config.settings import settings
    settings.demo_mode = True  # Force demo mode for evaluation consistency

    from graph.state_machine import run_compliance_check

    dataset = load_golden_dataset()
    if sample_size:
        dataset = dataset[:sample_size]

    print(f"\n{'='*60}")
    print(f"ESG RAG Evaluation — {len(dataset)} questions")
    print(f"{'='*60}\n")

    eval_samples = []
    predicted_statuses = []

    for i, item in enumerate(dataset, 1):
        question = item["question"]
        ground_truth = item["ground_truth_status"]

        print(f"[{i}/{len(dataset)}] {question[:70]}...")

        try:
            state = run_compliance_check(question, hitl_approved=True)
            report = state.get("final_report")

            if report:
                # Build Ragas sample
                contexts = [c.text for c in report.citations[:3]]
                answer = (
                    f"Status: {report.verdict.status.value}. "
                    f"Confidence: {report.verdict.confidence_percentage}. "
                    f"Key Gap: {report.verdict.key_gap}"
                )
                predicted_statuses.append(report.verdict.status.value)

                eval_samples.append({
                    "question": question,
                    "answer": answer,
                    "contexts": contexts,
                    "ground_truth": f"Expected: {ground_truth}. Gap: {item['ground_truth_gap']}",
                })

                # Simple accuracy check
                is_correct = report.verdict.status.value == ground_truth
                print(f"  Predicted: {report.verdict.status.value} | Expected: {ground_truth} | {'✓' if is_correct else '✗'}")
            else:
                print(f"  ERROR: No report generated")
                predicted_statuses.append("ERROR")

        except Exception as e:
            logger.error(f"Question {i} failed: {e}")
            predicted_statuses.append("ERROR")

    # ── Accuracy Metrics ──────────────────────────────────────────
    expected = [d["ground_truth_status"] for d in dataset[:len(predicted_statuses)]]
    correct = sum(p == e for p, e in zip(predicted_statuses, expected) if p != "ERROR")
    errors = predicted_statuses.count("ERROR")
    total = len(predicted_statuses)
    accuracy = correct / (total - errors) if (total - errors) > 0 else 0.0

    print(f"\n{'='*60}")
    print(f"Status Accuracy: {accuracy:.1%} ({correct}/{total - errors} non-error questions)")
    print(f"Errors: {errors}/{total}")

    # ── Ragas Metrics (if available) ──────────────────────────────
    ragas_metrics = {}
    if eval_samples:
        try:
            from ragas import evaluate
            from ragas.metrics import (
                context_precision,
                faithfulness,
                answer_relevancy,
            )
            from datasets import Dataset

            ragas_dataset = Dataset.from_list(eval_samples)
            result = evaluate(
                dataset=ragas_dataset,
                metrics=[context_precision, faithfulness, answer_relevancy],
            )
            ragas_metrics = result.to_pandas().mean().to_dict()

            print(f"\nRagas Metrics:")
            for k, v in ragas_metrics.items():
                print(f"  {k}: {v:.3f}")

        except ImportError:
            print("\n[WARN] Ragas not installed — skipping LLM-based metrics")
            print("Install with: pip install ragas datasets")
        except Exception as e:
            print(f"\n[WARN] Ragas evaluation failed: {e}")
            print("Note: Ragas requires an OpenAI API key for LLM-judged metrics")

    # ── Save report ────────────────────────────────────────────────
    metrics = {
        "evaluated_at": datetime.utcnow().isoformat(),
        "total_questions": total,
        "correct": correct,
        "errors": errors,
        "accuracy": round(accuracy, 3),
        "ragas": ragas_metrics,
        "predictions": predicted_statuses,
    }

    report_path = Path(__file__).parent / f"eval_report_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nEvaluation report saved: {report_path}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ESG RAG Evaluation")
    parser.add_argument("--sample", type=int, default=None, help="Number of questions to evaluate")
    args = parser.parse_args()
    run_evaluation(sample_size=args.sample)
