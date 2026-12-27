"""Runs the real model client against a local stand-in for the OpenAI API."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from auditor.config import settings
from auditor.llm import ChatLLM
from auditor.workflow import Auditor
from tests.conftest import LOAN, FakeLLM


@pytest.fixture
def server(monkeypatch):
    seen, answers = [], FakeLLM().answers
    behaviour = {"status": 200, "garbage": False}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            schema = body["response_format"]["json_schema"]
            content = "not json" if behaviour["garbage"] else json.dumps(answers[schema["name"]])
            reply = {
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }  # fmt: skip
            data = json.dumps(reply).encode()
            self.send_response(behaviour["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{http.server_port}/v1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(settings, "llm_model", "openai:test-model")
    monkeypatch.setattr(settings, "llm_requests_per_minute", 6000)
    yield seen, behaviour
    http.shutdown()


def test_full_audit_through_the_real_client(server, retriever):
    seen, _ = server
    a = Auditor(retriever, ChatLLM(), InMemorySaver())
    audit = a.start(LOAN)
    s = a.state(audit)
    assert not s.get("error"), s.get("error")
    assert a.status(audit) == "awaiting_approval" and s["classification"]["risk"] == "high_risk"
    assert len(seen) == 4 and all(b["response_format"]["json_schema"]["strict"] for b in seen)
    assert sum(t["tokens"]["in"] for t in s["trace"]) == 400


@pytest.mark.parametrize("failure", [{"garbage": True}, {"status": 401}])
def test_bad_replies_make_the_auditor_abstain(server, retriever, failure):
    server[1].update(failure)
    a = Auditor(retriever, ChatLLM(), InMemorySaver())
    s = a.state(a.start(LOAN))
    assert s["error"] and s["classification"]["risk"] == "insufficient_evidence"
    assert "test-key" not in json.dumps(s)


def test_gemini_client_is_installed_and_accepts_the_schemas(monkeypatch):
    monkeypatch.setattr(settings, "llm_model", "google_genai:gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "google_api_key", "test-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    from auditor.schemas import Classification, Critique, GapAnalysis, SystemProfile

    for schema in (SystemProfile, Classification, GapAnalysis, Critique):
        assert ChatLLM()._model.with_structured_output(schema, include_raw=True)


def test_mode_selection(monkeypatch):
    for key, expected in (("", False), ("k", True)):
        monkeypatch.setattr(settings, "google_api_key", key)
        monkeypatch.setattr(settings, "mode", "auto")
        monkeypatch.setattr(settings, "llm_model", "google_genai:x")
        assert settings.use_ai is expected
    monkeypatch.setattr(settings, "mode", "rules")
    assert not settings.use_ai
