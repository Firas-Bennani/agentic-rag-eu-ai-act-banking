"""The audit graph.

intake -> classify -> gaps -> critic -> verify -> approval (pauses) -> report
              ^_________________|  revise            |
              ^______________________________________|  rejected by the reviewer

Any model failure goes straight to the report, which then abstains.
"""

import hashlib
import json
import operator
import re
import sqlite3
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from auditor import prompts, security
from auditor.config import settings
from auditor.facts import facts_for
from auditor.graph import obligations_for
from auditor.llm import LLM, ChatLLM, LLMError
from auditor.report import render
from auditor.retrieval import Retriever
from auditor.schemas import Classification, Critique, GapAnalysis, GapStatus, Provision, Risk, SystemProfile
from auditor.verify import contains, problem


class AuditState(TypedDict, total=False):
    description: str
    warnings: list[str]
    profile: dict
    evidence: list[str]  # ids of every provision the agents were shown
    classification: dict
    gaps: list[dict]
    facts: list[dict]
    engine: str
    critique: dict
    revisions: int
    feedback: list[str]
    queries: list[str]
    removed: list[str]
    decision: dict
    draft_hash: str
    report: str
    error: str
    trace: Annotated[list[dict], operator.add]


def draft_hash(state: AuditState) -> str:
    """Fingerprint of what the reviewer saw. The report must match it."""
    draft = {k: state.get(k) for k in ("description", "classification", "gaps", "facts", "removed", "warnings")}
    return hashlib.sha256(json.dumps(draft, sort_keys=True).encode()).hexdigest()[:16]


def show(provisions: list[Provision]) -> str:
    return "\n\n".join(f"[{p.id}] {p.title}\n{p.text}" for p in provisions)


QUESTIONS = {
    r"purpose|function|goal|what .*does|decision": "What does the system do, and what is its result used for?",
    r"affect|people|subject|person|who": "Who does it assess or affect: individuals, companies or employees?",
    r"use.?case|domain|area": "What is it used for: loans, fraud, hiring, customer service, or something else?",
    r"role|provider|deployer|built|supplier|vendor": "Did the bank build it, or buy it from a supplier?",
    r"data|input": "What data does it use?",
    r"oversight|human|review": "Who checks its results, and can they overrule it?",
}


def as_questions(missing: list[str]) -> list[str]:
    """Models sometimes answer with labels such as "affected_people". Users should only see questions."""
    asked = []
    for item in (m.strip() for m in missing):
        if item.endswith("?") and " " in item:
            asked.append(item)
        else:
            asked += [q for pattern, q in QUESTIONS.items() if re.search(pattern, item, re.I)][:1]
    return list(dict.fromkeys(asked)) or list(QUESTIONS.values())[:2]


class Auditor:
    def __init__(self, retriever: Retriever, llm: LLM | None = None, checkpointer: BaseCheckpointSaver | None = None):
        self.retriever = retriever
        self.llm = llm or ChatLLM()
        if checkpointer is None:
            settings.audits_db.parent.mkdir(exist_ok=True)
            checkpointer = SqliteSaver(sqlite3.connect(settings.audits_db, check_same_thread=False))
        self.graph = self._build(checkpointer)

    # ---- agents -------------------------------------------------------------

    def intake(self, s: AuditState) -> dict:
        profile, usage = self.llm.structured(prompts.INTAKE, security.fence(s["description"]), SystemProfile)
        out: dict[str, Any] = {
            "profile": profile.model_dump(mode="json"),
            "warnings": security.scan(s["description"]),
            "revisions": 0,
            "engine": self.llm.name,
            "_usage": usage,
        }
        if not profile.enough_information:
            out["profile"]["missing_information"] = as_questions(profile.missing_information)
            out["classification"] = Classification(
                risk=Risk.INSUFFICIENT,
                reasoning="The description does not say enough to classify the system.",
                claims=[],
            ).model_dump(mode="json")
        return out

    def classify(self, s: AuditState) -> dict:
        profile = SystemProfile(**s["profile"])
        ids = self.retriever.graph.for_use_cases(profile.use_cases)
        found = self.retriever.get(ids)
        for query in [f"{profile.purpose} {profile.affected_people}", *s.get("queries", [])]:
            found += self.retriever.hybrid(query)
        found += self.retriever.get([n for i in ids[:3] for n in self.retriever.graph.neighbours(i, 2)])
        provisions = list({p.id: p for p in found}.values())
        user = "\n\n".join(
            [
                security.fence(s["description"]),
                f"Profile: {json.dumps(s['profile'])}",
                f"Reviewer and critic feedback to address: {json.dumps(s.get('feedback', []))}",
                f"Provisions:\n{show(provisions)}",
            ]
        )
        result, usage = self.llm.structured(prompts.CLASSIFY, user, Classification)
        return {
            "classification": result.model_dump(mode="json"),
            "evidence": [p.id for p in provisions],
            "_usage": usage,
        }

    def gaps(self, s: AuditState) -> dict:
        classification = Classification(**s["classification"])
        profile = SystemProfile(**s["profile"])
        duties = self.retriever.get(obligations_for(classification.risk, profile.role, profile.use_cases))
        if not duties:
            return {"gaps": []}
        user = "\n\n".join(
            [
                security.fence(s["description"]),
                f"Risk class: {classification.risk}. Bank's role: {profile.role}",
                f"Feedback to address: {json.dumps(s.get('feedback', []))}",
                f"Provisions:\n{show(duties)}",
            ]
        )
        result, usage = self.llm.structured(prompts.GAPS, user, GapAnalysis)
        return {
            "gaps": [g.model_dump(mode="json") for g in result.gaps],
            "evidence": list(dict.fromkeys(s["evidence"] + [p.id for p in duties])),
            "_usage": usage,
        }

    def critic(self, s: AuditState) -> dict:
        user = "\n\n".join(
            [
                security.fence(s["description"]),
                f"Draft classification: {json.dumps(s['classification'])}",
                f"Draft gaps: {json.dumps(s['gaps'])}",
                f"Provisions:\n{show(self.retriever.get(s['evidence']))}",
            ]
        )
        result, usage = self.llm.structured(prompts.CRITIC, user, Critique)
        return {
            "critique": result.model_dump(mode="json"),
            "feedback": result.issues,
            "queries": result.follow_up_queries[:3],
            "revisions": s["revisions"] + 1,
            "_usage": usage,
        }

    def verify(self, s: AuditState) -> dict:
        """Drop every claim whose quote is not in the law. If nothing is left, abstain."""
        classification = Classification(**s["classification"])
        allowed, removed, kept = set(s["evidence"]), [], []
        for claim in classification.claims:
            why = problem(claim, self.retriever.by_id, allowed)
            if why:
                removed.append(f"{claim.statement} ({why})")
            else:
                kept.append(claim)
        classification.claims = kept
        if not kept and classification.risk != Risk.INSUFFICIENT:
            classification.risk = Risk.INSUFFICIENT
            classification.reasoning = "No legal claim survived the citation check, so no risk class is given."

        gaps = []
        for gap in GapAnalysis(gaps=s["gaps"]).gaps:
            why = problem(gap.obligation, self.retriever.by_id, allowed)
            if why:
                removed.append(f"{gap.obligation.statement} ({why})")
                continue
            if gap.status != GapStatus.MISSING and not contains(s["description"], gap.system_evidence):
                removed.append(f"Evidence for {gap.obligation.provision_id} is not in the description; marked missing")
                gap.status, gap.system_evidence = GapStatus.MISSING, ""
            gaps.append(gap.model_dump(mode="json"))
        if classification.risk == Risk.INSUFFICIENT:
            gaps = []
        facts = [f for f in facts_for(classification) if contains(self.retriever.text(f.provision_id), f.quote)]
        return {
            "classification": classification.model_dump(mode="json"),
            "gaps": gaps,
            "facts": [f.model_dump() for f in facts],
            "removed": removed,
        }

    def approval(self, s: AuditState) -> dict:
        fingerprint = draft_hash(s)
        decision = interrupt({"draft_hash": fingerprint})  # execution stops here until a human answers
        comment = decision.get("comment", "")
        out = {"decision": decision, "draft_hash": fingerprint}
        if not decision["approved"]:
            out |= {"feedback": [f"Human reviewer: {comment}"], "queries": [comment] if comment else [], "revisions": 0}
        return out

    def report(self, s: AuditState) -> dict:
        if not s.get("error") and s["classification"]["risk"] != Risk.INSUFFICIENT and s["draft_hash"] != draft_hash(s):
            raise RuntimeError("The draft changed after approval")
        return {"report": render(s)}

    # ---- wiring -------------------------------------------------------------

    def _node(self, name: str, fn: Callable[[AuditState], dict]) -> Callable[[AuditState], dict]:
        def run(state: AuditState) -> dict:
            start = time.perf_counter()
            error = ""
            try:
                out = fn(state)
            except LLMError as e:
                error = f"{name}: {e}"
                abstained = Classification(risk=Risk.INSUFFICIENT, reasoning="The audit could not finish.", claims=[])
                out = {"error": error, "classification": abstained.model_dump(mode="json"), "gaps": []}
            usage = out.pop("_usage", {"in": 0, "out": 0})
            ms = round((time.perf_counter() - start) * 1000)
            return out | {"trace": [{"step": name, "ms": ms, "tokens": usage, "error": error}]}

        return run

    def _build(self, checkpointer: BaseCheckpointSaver):
        g = StateGraph(AuditState)
        for name in ("intake", "classify", "gaps", "critic", "verify", "approval", "report"):
            g.add_node(name, self._node(name, getattr(self, name)))

        def unless_failed(target: str) -> Callable[[AuditState], str]:
            return lambda s: "report" if s.get("error") else target

        def after_intake(s: AuditState) -> str:
            return "report" if s.get("error") or "classification" in s else "classify"

        def after_critic(s: AuditState) -> str:
            if s.get("error"):
                return "report"
            retry = not s["critique"]["approved"] and s["revisions"] < settings.max_revisions
            return "classify" if retry else "verify"

        def after_verify(s: AuditState) -> str:
            return "report" if s["classification"]["risk"] == Risk.INSUFFICIENT else "approval"

        g.add_edge(START, "intake")
        g.add_conditional_edges("intake", after_intake, ["classify", "report"])
        g.add_conditional_edges("classify", unless_failed("gaps"), ["gaps", "report"])
        g.add_conditional_edges("gaps", unless_failed("critic"), ["critic", "report"])
        g.add_conditional_edges("critic", after_critic, ["classify", "verify", "report"])
        g.add_conditional_edges("verify", after_verify, ["approval", "report"])
        g.add_conditional_edges(
            "approval", lambda s: "report" if s["decision"]["approved"] else "classify", ["report", "classify"]
        )
        g.add_edge("report", END)
        return g.compile(checkpointer=checkpointer)

    # ---- public API ---------------------------------------------------------

    @staticmethod
    def _config(audit_id: str) -> dict:
        return {"configurable": {"thread_id": audit_id}}

    def start(self, description: str, on_step: Callable[[str], None] | None = None) -> str:
        description = description.strip()
        if not description or len(description) > settings.max_description_chars:
            raise ValueError(f"The description must have 1 to {settings.max_description_chars} characters")
        audit_id = uuid.uuid4().hex
        self._run({"description": description, "trace": []}, audit_id, on_step)
        return audit_id

    def decide(self, audit_id: str, approved: bool, reviewer: str, comment: str = "", on_step=None) -> None:
        if self.status(audit_id) != "awaiting_approval":
            raise ValueError("This audit is not waiting for a decision")
        if not reviewer.strip():
            raise ValueError("A reviewer name is required")
        decision = {
            "approved": approved,
            "reviewer": reviewer.strip(),
            "comment": comment.strip(),
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self._run(Command(resume=decision), audit_id, on_step)

    def _run(self, payload, audit_id: str, on_step) -> None:
        for update in self.graph.stream(payload, self._config(audit_id), stream_mode="updates"):
            for name in update:
                if on_step and not name.startswith("__"):
                    on_step(name)

    def state(self, audit_id: str) -> AuditState:
        values = self.graph.get_state(self._config(audit_id)).values
        if not values:
            raise KeyError(audit_id)
        return values

    def status(self, audit_id: str) -> str:
        self.state(audit_id)
        waiting = "approval" in self.graph.get_state(self._config(audit_id)).next
        return "awaiting_approval" if waiting else "done"
