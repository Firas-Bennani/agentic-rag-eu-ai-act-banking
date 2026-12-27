"""Compare basic RAG with the full auditor on the same cases and the same model.

python -m evals.run --retrieval-only   # no LLM key needed
python -m evals.run                    # calls the configured LLM and updates the README
"""

import argparse
import json
import re
import time
from datetime import UTC, datetime
from statistics import mean, median

from langgraph.checkpoint.memory import InMemorySaver

from auditor import baseline, prompts, security
from auditor.config import ROOT, settings
from auditor.corpus import load
from auditor.llm import ChatLLM, LLMError
from auditor.retrieval import Retriever
from auditor.rules import RuleEngine
from auditor.schemas import Claim, Risk, SystemProfile
from auditor.verify import problem
from auditor.workflow import Auditor

WORDING = json.loads((ROOT / "evals" / "wording.json").read_text(encoding="utf-8"))
CASES = json.loads((ROOT / "evals" / "cases.json").read_text(encoding="utf-8"))
MAX_FAILED = 2  # more failed calls than this and the scores would mean nothing


def retrieval_scores(retriever: Retriever, cases: list[dict]) -> dict[str, float]:
    """Share of expected provisions found in the top results."""
    methods = {
        "Vector only": retriever.dense,
        "Hybrid": lambda q: retriever.hybrid(q, rerank=False),
        "Hybrid + reranking": retriever.hybrid,
    }
    cited = [c for c in cases if c["cites"]]
    return {
        name: mean(
            len(set(c["cites"]) & {p.id for p in search(c["description"])}) / len(c["cites"]) for c in cited
        )
        for name, search in methods.items()
    }  # fmt: skip


def run_case(kind: str, case: dict, retriever: Retriever, auditor: Auditor, llm) -> dict:
    start = time.perf_counter()
    error = ""
    if kind == "basic":
        try:
            result, usage = baseline.classify(retriever, llm, case["description"])
            risk, claims = result.risk, result.claims
        except LLMError as e:
            risk, claims, usage, error = None, [], {"in": 0, "out": 0}, str(e)
    else:
        state = auditor.state(auditor.start(case["description"]))
        risk = Risk(state["classification"]["risk"])
        claims = [Claim(**c) for c in state["classification"]["claims"]]
        usage = {k: sum(t["tokens"][k] for t in state["trace"]) for k in ("in", "out")}
        error = state.get("error", "")
    return {
        "id": case["id"],
        "expected": case["risk"],
        "predicted": None if error else str(risk),
        "correct": not error and risk == case["risk"],  # a crash never counts as a correct abstention
        "claims": len(claims),
        "valid_claims": sum(problem(c, retriever.by_id) is None for c in claims),
        "cited_expected": not error and set(case["cites"]) <= {c.provision_id for c in claims},
        "has_expected": bool(case["cites"]),
        "seconds": round(time.perf_counter() - start, 2),
        "tokens": usage,
        "error": error,
    }


def summarise(rows: list[dict]) -> dict:
    claims = sum(r["claims"] for r in rows)
    tokens = {k: mean(r["tokens"][k] for r in rows) for k in ("in", "out")}
    prices = settings.price_input_per_mtok, settings.price_output_per_mtok
    return {
        "Correct risk class": f"{sum(r['correct'] for r in rows)}/{len(rows)}",
        "Cited the expected provision": f"{sum(r['cited_expected'] for r in rows if r['has_expected'])}"
        f"/{sum(r['has_expected'] for r in rows)}",
        "Citations that are genuine": f"{sum(r['valid_claims'] for r in rows)}/{claims}",
        "Failed runs": str(sum(bool(r["error"]) for r in rows)),
        "Median time": f"{median(r['seconds'] for r in rows):.1f} s",
        "Tokens per audit": f"{tokens['in'] + tokens['out']:,.0f}",
        "Cost per audit": "not configured"
        if None in prices
        else f"${(tokens['in'] * prices[0] + tokens['out'] * prices[1]) / 1e6:.4f}",
    }


def table(columns: dict[str, dict]) -> str:
    names = list(columns)
    rows = [f"| | {' | '.join(names)} |", "|---|" + "---|" * len(names)]
    rows += [f"| {m} | {' | '.join(columns[n][m] for n in names)} |" for m in columns[names[0]]]
    return "\n".join(rows)


def update_readme(marker: str, body: str) -> None:
    path = ROOT / "README.md"
    pattern = rf"(<!-- {marker}:start -->).*?(<!-- {marker}:end -->)"
    text = re.sub(pattern, lambda m: f"{m[1]}\n{body}\n{m[2]}", path.read_text(encoding="utf-8"), flags=re.S)
    path.write_text(text, encoding="utf-8")


def wording_scores(retriever: Retriever) -> str:
    """How the rule-based mode copes with wording it was not written for."""
    auditor = Auditor(retriever, RuleEngine(retriever.by_id), InMemorySaver())
    lines = ["| Test set | Correct | Asked for more detail | Too lenient |", "|---|---|---|---|"]
    order = ["prohibited", "high_risk", "transparency", "minimal"]
    for name in dict.fromkeys(c["set"] for c in WORDING):
        cases = [c for c in WORDING if c["set"] == name]
        rows = [run_case("auditor", c, retriever, auditor, None) for c in cases]
        abstained = sum(r["predicted"] == "insufficient_evidence" != r["expected"] for r in rows)
        known = [r for r in rows if r["predicted"] in order and r["expected"] in order]
        lenient = sum(order.index(r["predicted"]) > order.index(r["expected"]) for r in known)
        lines.append(f"| {name} | {sum(r['correct'] for r in rows)}/{len(rows)} | {abstained} | {lenient} |")
    return "\n".join(lines)


def check_model(llm: ChatLLM) -> None:
    """One cheap call first, so a bad key or an empty quota stops the run at once."""
    try:
        llm.structured(prompts.INTAKE, security.fence(CASES[0]["description"]), SystemProfile)
    except LLMError as e:
        raise SystemExit(f"The AI model is not available: {e}. Nothing was published.") from e


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ai", action="store_true", help="skip everything that calls a paid or limited model")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cases = CASES[: args.limit]
    retriever = Retriever(load())
    save = not args.limit

    scores = {} if retriever.keyword_only else retrieval_scores(retriever, cases)
    if scores:
        body = "| Search | Expected rule found in the top 8 |\n|---|---|\n"
        body += "\n".join(f"| {k} | {v:.0%} |" for k, v in scores.items())
        print(body)
        if save:
            update_readme("retrieval", body)
    wording = wording_scores(retriever)
    print("\n" + wording)
    if save:
        update_readme("wording", wording)

    use_ai = settings.use_ai and not args.no_ai
    llm = ChatLLM() if use_ai else None
    kinds = ["basic", "auditor", "rules"] if use_ai else ["rules"]
    auditors = {"rules": Auditor(retriever, RuleEngine(retriever.by_id), InMemorySaver())}
    if use_ai:
        auditors["auditor"] = Auditor(retriever, llm, InMemorySaver())
        if retriever.keyword_only:
            raise SystemExit("The comparison needs the search models. Check your internet connection.")
    if use_ai:
        check_model(llm)
    results: dict[str, list[dict]] = {k: [] for k in kinds}
    for case in cases:
        for kind, rows in results.items():
            rows.append(run_case(kind, case, retriever, auditors.get(kind), llm))
            r = rows[-1]
            print(
                f"{'ok ' if r['correct'] else 'BAD'} {kind:8} {case['id']:18} {r['predicted']} {r['error']}", flush=True
            )
            if [bool(x["error"]) for x in rows[-3:]] == [True] * 3:
                raise SystemExit(
                    "Three calls in a row failed, so nothing was published. The free limit may be used up."
                )
    for kind, rows in results.items():  # one more try for calls that failed, not for wrong answers
        for n, case in enumerate(cases):
            if rows[n]["error"]:
                rows[n] = run_case(kind, case, retriever, auditors.get(kind), llm)
        failed = sum(bool(r["error"]) for r in rows)
        if failed > MAX_FAILED:
            raise SystemExit(f"{failed} {kind} runs failed, so nothing was published.")

    titles = {"basic": "Basic RAG", "auditor": "This auditor (AI)", "rules": "Rule-based mode"}
    summary = table({titles[k]: summarise(rows) for k, rows in results.items()})
    model = f"`{settings.llm_model}`" if use_ai else "no AI model"
    note = (
        f"{len(cases)} cases, {model}, {datetime.now(UTC):%Y-%m-%d}. The rules were written with these cases in view."
    )
    print("\n" + summary)
    if save:
        out = ROOT / "evals" / "results"
        out.mkdir(exist_ok=True)
        data = {"model": model, "table": summary, "note": note, "retrieval": scores, "cases": results}
        (out / "latest.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        update_readme("results", f"{summary}\n\n{note}")


if __name__ == "__main__":
    main()
