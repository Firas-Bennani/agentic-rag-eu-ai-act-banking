import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from auditor import api, mcp_server, service
from auditor.config import settings
from auditor.retrieval import Retriever
from evals import run as evals
from tests.conftest import LOAN, FakeModels


@pytest.fixture
def client(make):
    auditor = make()
    api.app.dependency_overrides[api.get_auditor] = lambda: auditor
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_api_flow(client):
    created = client.post("/audits", json={"description": LOAN})
    assert created.status_code == 201 and created.json()["status"] == "awaiting_approval"
    url = f"/audits/{created.json()['id']}"
    done = client.post(f"{url}/decision", json={"approved": True, "reviewer": "Amina"})
    assert done.json()["status"] == "done" and "report" in done.json()
    assert client.post(f"{url}/decision", json={"approved": True, "reviewer": "A"}).status_code == 409
    assert client.get("/audits/unknown").status_code == 404
    assert client.post("/audits", json={"description": "   "}).status_code == 422


def test_api_key(client, monkeypatch):
    monkeypatch.setattr(api.settings, "api_key", "test-key")
    assert client.get("/search", params={"q": "credit"}).status_code == 401
    assert client.get("/search", params={"q": "credit"}, headers={"X-API-Key": "test-key"}).status_code == 200


def test_mcp_tools_cannot_approve(make, monkeypatch):
    from mcp import Client

    auditor = make()
    monkeypatch.setattr(mcp_server, "get_auditor", lambda: auditor)

    async def talk():
        async with Client(mcp_server.server) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            found = await c.call_tool("get_provision", {"provision_id": "Annex III(5)(b)"})
            draft = await c.call_tool("draft_audit", {"system_description": LOAN})
            return tools, found.content[0].text, json.loads(draft.content[0].text)

    tools, provision, draft = asyncio.run(talk())
    assert tools == {"search_ai_act", "get_provision", "draft_audit"}
    assert "creditworthiness" in provision
    assert draft["status"] == "awaiting_approval"


def open_app(auditor, monkeypatch):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(service, "get_auditor", lambda: auditor)
    return AppTest.from_file("../streamlit_app.py", default_timeout=30).run()


def press(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def test_web_app_audit_and_approval(make, monkeypatch):
    app = open_app(make(), monkeypatch)
    app.text_area(key="description").set_value(LOAN).run()
    press(app, "Run audit")
    assert not app.exception and any("Your decision" in s.value for s in app.subheader)
    press(app, "Approve draft")
    assert "Enter your name" in app.error[0].value
    app.text_input[0].set_value("Amina")
    press(app, "Approve draft")
    assert not app.exception and "Approved by Amina" in app.success[0].value


def test_web_app_survives_empty_input_and_failure(make, crash, monkeypatch):
    app = open_app(make(Classification=crash), monkeypatch)
    press(app, "Run audit")
    assert "first" in app.warning[0].value
    app.text_area(key="description").set_value(LOAN).run()
    press(app, "Run audit")
    assert not app.exception and "did not answer" in app.error[0].value


def test_web_app_daily_limit(make, monkeypatch):
    monkeypatch.setattr(settings, "max_ai_audits_per_day", 1)
    auditor = make()
    app = open_app(auditor, monkeypatch)
    app.text_area(key="description").set_value(LOAN).run()
    press(app, "Run audit")
    calls = len(auditor.llm.calls)
    press(app, "Run audit")
    assert "today's limit" in app.warning[0].value and len(auditor.llm.calls) == calls


def test_html_is_escaped(make):
    from auditor import ui
    from auditor.report import render

    evil = "<script>alert(1)</script>"
    a = make(Classification=dict(risk="high_risk", reasoning=evil, claims=[]))
    a_state = {"classification": dict(risk="high_risk", reasoning=evil, claims=[])}
    assert "<script>" not in ui.verdict(a_state["classification"]) + ui.printable(render(a_state))
    assert "<script>" not in ui.claims([dict(statement=evil, provision_id=evil, quote=evil)])
    assert a.llm.name == "fake"


def test_search_falls_back_to_keywords_when_models_cannot_load(provisions, monkeypatch, tmp_path):
    class Broken:
        def embed(self, texts, query=False):
            raise OSError("no network")

    r = Retriever(provisions, Broken())
    assert r.keyword_only
    assert "Annex III(5)(b)" in [p.id for p in r.hybrid("creditworthiness of natural persons", 3)]


def test_document_vectors_are_saved_and_reused(provisions, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "vectors_path", tmp_path / "v.npz")
    monkeypatch.setattr("auditor.retrieval.FastEmbedModels", FakeModels)
    first = Retriever(provisions)

    def no_documents(self, texts, query=False):
        assert query, "documents were embedded again"
        return FakeModels.embed(FakeModels(), texts)

    monkeypatch.setattr("auditor.retrieval.FastEmbedModels", type("M", (FakeModels,), {"embed": no_documents}))
    second = Retriever(provisions)
    assert not second.keyword_only
    assert [p.id for p in second.hybrid("credit score")] == [p.id for p in first.hybrid("credit score")]


def test_hybrid_search_finds_credit_scoring(retriever):
    assert "Annex III(5)(b)" in [p.id for p in retriever.hybrid("creditworthiness of natural persons", 3)]


def test_evaluation_never_counts_a_crash_as_correct(make, crash, retriever):
    a = make(SystemProfile=crash)
    vague = {"id": "v", "risk": "insufficient_evidence", "cites": [], "description": "Vague"}
    row = evals.run_case("auditor", vague, retriever, a, a.llm)
    assert row["error"] and not row["correct"]


def test_evaluation_summary(make, retriever):
    a = make()
    case = {"id": "c", "risk": "high_risk", "cites": ["Annex III(5)(b)"], "description": LOAN}
    rows = [evals.run_case(k, case, retriever, a, a.llm) for k in ("basic", "auditor")]
    assert all(r["correct"] and r["cited_expected"] and r["valid_claims"] == 1 for r in rows)
    assert "1/1" in evals.table({"A": evals.summarise(rows[:1]), "B": evals.summarise(rows[1:])})


def test_eval_cases_are_well_formed():
    assert len({c["id"] for c in evals.CASES}) == len(evals.CASES) == 20
