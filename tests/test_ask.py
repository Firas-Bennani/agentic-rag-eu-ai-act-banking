import pytest

from auditor.ask import PERSONAL_DATA, ask, is_question
from auditor.rules import RuleEngine
from evals.run import CASES, WORDING
from tests.conftest import FakeLLM
from tests.test_interfaces import open_app, press

QUESTION = "can we train on client data"
RULE = "Training, validation and testing data sets shall be relevant, sufficiently representative"


def reply(quote=RULE, answered=True):
    claim = dict(statement="Data must be relevant", provision_id="Art. 10(3)", quote=quote)
    return FakeLLM(Answer=dict(answered=answered, answer="It depends.", claims=[claim]))


@pytest.mark.parametrize(
    "text",
    [
        QUESTION,
        "can i save my clients' personal data and let the ai agent that im building learn it?",
        "What is the fine for a banned system?",
        "Is credit scoring high-risk? When does it apply?",
        "Peut-on utiliser les données des clients ?",
    ],
)
def test_questions_are_recognised(text):
    assert is_question(text)


@pytest.mark.parametrize("case", CASES + WORDING, ids=lambda c: c["id"])
def test_system_descriptions_still_get_a_full_audit(case):
    assert not is_question(case["description"])


def test_answer_comes_with_a_genuine_quote(law):
    r = ask(law, reply(), QUESTION)
    assert r.answer == "It depends." and r.claims[0].provision_id == "Art. 10(3)" and r.personal_data


@pytest.mark.parametrize("llm", [reply(quote="Banks may always train on client data"), reply(answered=False)])
def test_no_answer_without_a_genuine_quote(law, llm):
    r = ask(law, llm, QUESTION)
    assert r.answer == "" and r.claims == [] and "Art. 2(7)" in r.related


def test_model_failure_gives_no_answer(law, crash):
    r = ask(law, FakeLLM(Answer=crash), QUESTION)
    assert r.error and not r.answer


def test_rule_mode_shows_the_closest_rules(law):
    r = ask(law, RuleEngine(law.by_id), QUESTION)
    assert not r.answer and "Art. 10(3)" in r.related


def test_data_note_only_for_personal_data():
    assert PERSONAL_DATA.search("Can we store information about our customers?")
    assert not PERSONAL_DATA.search("What is the fine for a banned system?")


def test_web_app_answers_the_question(law, monkeypatch):
    from langgraph.checkpoint.memory import InMemorySaver

    from auditor.workflow import Auditor

    app = open_app(Auditor(law, reply(), InMemorySaver()), monkeypatch)
    app.text_area(key="description").set_value(QUESTION).run()
    press(app, "Run")
    shown = " ".join(str(h.proto) for h in app.get("html"))
    assert not app.exception and "It depends." in shown and "GDPR" in shown and "Insufficient" not in shown
