import pytest

from auditor.rules import RuleEngine
from evals import run as evals
from tests.conftest import FakeLLM


def start(monkeypatch, law, llm):
    published = []
    monkeypatch.setattr(evals, "Retriever", lambda _: law)
    monkeypatch.setattr(law, "keyword_only", False)
    monkeypatch.setattr(evals, "retrieval_scores", lambda *_: {})
    monkeypatch.setattr(law, "dense", law.keyword)
    monkeypatch.setattr(law, "hybrid", law.keyword)
    monkeypatch.setattr(type(evals.settings), "use_ai", True)
    monkeypatch.setattr(evals, "ChatLLM", lambda: llm)
    monkeypatch.setattr(evals, "update_readme", lambda marker, body: published.append((marker, body)))
    monkeypatch.setattr("sys.argv", ["run"])
    return published


def test_empty_quota_stops_at_once_and_publishes_no_scores(monkeypatch, law, crash):
    llm = FakeLLM(SystemProfile=crash)
    published = start(monkeypatch, law, llm)
    with pytest.raises(SystemExit, match="not available"):
        evals.main()
    assert len(llm.calls) == 1 and "results" not in dict(published)


def test_quota_running_out_midway_publishes_no_scores(monkeypatch, law, crash):
    llm = FakeLLM(Classification=crash)
    published = start(monkeypatch, law, llm)
    with pytest.raises(SystemExit, match="in a row"):
        evals.main()
    assert "results" not in dict(published)


def test_one_failed_call_is_retried_and_then_published(monkeypatch, law, crash, tmp_path):
    class Flaky(RuleEngine):
        calls = 0

        def structured(self, *args):
            Flaky.calls += 1
            if Flaky.calls == 5:
                raise crash
            return super().structured(*args)

    published = start(monkeypatch, law, Flaky(law.by_id))
    monkeypatch.setattr(evals, "ROOT", tmp_path)
    (tmp_path / "evals").mkdir()
    evals.main()
    assert "| Failed runs | 0 | 0 | 0 |" in dict(published)["results"]
