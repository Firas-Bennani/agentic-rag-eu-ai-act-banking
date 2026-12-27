import re
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from auditor.config import settings
from auditor.corpus import load, parse
from auditor.llm import LLMError
from auditor.retrieval import Retriever, tokenize
from auditor.schemas import Answer, Classification, Critique, GapAnalysis, SystemProfile
from auditor.workflow import Auditor

LOAN = "A vendor model scores individuals who apply for loans. A trained loan officer reviews every score."
QUOTE = "evaluate the creditworthiness of natural persons or establish their credit score"


def mini_act_text() -> str:
    text = (Path(__file__).parent / "mini_act.txt").read_text(encoding="utf-8")
    text = text.replace("PADDING", "further conditions apply to this practice. " * 45)

    def stubs(first: int, last: int) -> str:
        return "\n".join(f"Article {n}\nPlaceholder {n}\n1.   Placeholder rule {n}." for n in range(first, last + 1))

    return text.replace("FILLER2", stubs(28, 49)).replace("FILLER", stubs(7, 25))


class FakeModels:
    """Offline stand-ins: hashed words for vectors, word overlap for reranking."""

    def embed(self, texts, query=False):
        out = []
        for t in texts:
            v = [0.01] * 64
            for w in tokenize(t):
                v[sum(map(ord, w)) % 64] += 1
            out.append(v)
        return out

    def rerank(self, query, texts):
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(t)))) for t in texts]


class FakeLLM:
    """Returns scripted answers per schema. A list is consumed one item per call."""

    name = "fake"

    def __init__(self, **overrides):
        self.calls = []
        self.answers = {
            "SystemProfile": dict(
                purpose="Scores loan applicants", use_cases=["credit_assessment"], affected_people="natural persons",
                role="deployer", enough_information=True, missing_information=[],
            ),
            "Classification": dict(
                risk="high_risk", reasoning="It scores individuals.",
                claims=[dict(statement="Credit scoring is listed", provision_id="Annex III(5)(b)", quote=QUOTE)],
            ),
            "GapAnalysis": dict(gaps=[dict(
                obligation=dict(statement="Assign human oversight", provision_id="Art. 26(2)",
                                quote="Deployers shall assign human oversight to natural persons"),
                status="partial", system_evidence="A trained loan officer reviews every score", action="Document it",
            )]),
            "Critique": dict(approved=True, issues=[], follow_up_queries=[]),
        } | overrides  # fmt: skip

    def structured(self, system, user, schema):
        assert schema in (SystemProfile, Classification, GapAnalysis, Critique, Answer)
        self.calls.append((schema.__name__, user))
        answer = self.answers[schema.__name__]
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, Exception):
            raise answer
        return schema(**answer), {"in": 10, "out": 5}


@pytest.fixture(scope="session")
def law():
    """The real AI Act, searched by keyword so that no model download is needed."""
    old, settings.search_mode = settings.search_mode, "keyword"
    try:
        return Retriever(load())
    finally:
        settings.search_mode = old


@pytest.fixture(scope="session")
def provisions():
    return parse(mini_act_text())


@pytest.fixture(scope="session")
def retriever(provisions):
    return Retriever(provisions, FakeModels())


@pytest.fixture
def make(retriever):
    def build(**overrides) -> Auditor:
        return Auditor(retriever, FakeLLM(**overrides), InMemorySaver())

    return build


@pytest.fixture
def crash():
    return LLMError("Timeout from test")


def section(report: str, title: str) -> str:
    m = re.search(rf"## {re.escape(title)}\n(.*?)(?=\n\n|\Z)", report, re.S)
    return m[1] if m else ""
