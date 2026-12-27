"""Checks against the real consolidated AI Act shipped in data/."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from auditor import facts, rules
from auditor.corpus import validate
from auditor.graph import DEPLOYER_DUTIES, PROVIDER_DUTIES, TRANSPARENCY_DUTIES, USE_CASE_PROVISIONS, obligations_for
from auditor.schemas import Claim, Risk, Role, UseCase
from auditor.verify import contains, problem
from auditor.workflow import Auditor
from evals.run import CASES, WORDING

STRICTNESS = ["prohibited", "high_risk", "transparency", "minimal"]


@pytest.fixture(scope="module")
def auditor(law):
    return Auditor(law, rules.RuleEngine(law.by_id), InMemorySaver())


def test_law_is_complete(law):
    validate(law.provisions)
    parents = {p.parent for p in law.provisions}
    assert {f"Art. {n}" for n in range(1, 114)} <= parents
    assert {"Art. 4a", "Art. 60a", "Art. 75a", "Art. 75b", "Art. 75c", "Art. 75d"} <= parents
    assert sum(p.startswith("Annex") for p in parents) == 14


def test_everything_the_code_points_to_exists(law):
    ids = {i for group in [*USE_CASE_PROVISIONS.values(), *TRANSPARENCY_DUTIES.values()] for i in group}
    assert ids | set(DEPLOYER_DUTIES) | set(PROVIDER_DUTIES) <= set(law.by_id)


def test_every_built_in_quote_is_in_the_law(law):
    built_in = [(p, q) for _, _, claims in rules.ANSWERS.values() for _, p, q in claims]
    built_in += [(p, d[1]) for p, d in rules.DUTIES.items()]
    for p, q in built_in:
        assert problem(Claim(statement="s", provision_id=p, quote=q), law.by_id) is None, (p, q)


@pytest.mark.parametrize("risk", ["prohibited", "high_risk", "transparency", "minimal"])
def test_deadlines_and_fines_are_quoted_from_the_law(law, risk):
    for source in ("Annex III(5)(b)", "Art. 6(1)"):
        c = dict(risk=risk, reasoning="", claims=[dict(statement="s", provision_id=source, quote="q")])
        found = facts.facts_for(facts.Classification(**c))
        assert found and all(contains(law.text(f.provision_id), f.quote) for f in found)


def test_every_duty_has_an_explanation():
    for risk in (Risk.HIGH, Risk.TRANSPARENCY, Risk.MINIMAL):
        assert set(obligations_for(risk, Role.UNKNOWN, list(UseCase))) <= set(rules.DUTIES)


def test_impact_assessment_only_where_the_law_names_it():
    def duties(use_case):
        return obligations_for(Risk.HIGH, Role.DEPLOYER, [use_case])

    assert "Art. 27(1)" in duties(UseCase.CREDIT) and "Art. 27(1)" in duties(UseCase.INSURANCE)
    assert "Art. 27(1)" not in duties(UseCase.HIRING)
    assert "Art. 26(7)" in duties(UseCase.WORKFORCE) and "Art. 26(7)" not in duties(UseCase.CREDIT)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_rule_mode_on_the_main_cases(auditor, case):
    s = auditor.state(auditor.start(case["description"]))
    assert s["classification"]["risk"] == case["risk"]
    assert set(case["cites"]) <= {c["provision_id"] for c in s["classification"]["claims"]}
    assert not s.get("removed")


@pytest.mark.parametrize("case", WORDING, ids=lambda c: c["id"])
def test_rule_mode_is_never_too_lenient(auditor, case):
    got = auditor.state(auditor.start(case["description"]))["classification"]["risk"]
    if got in STRICTNESS and case["risk"] in STRICTNESS:
        assert STRICTNESS.index(got) <= STRICTNESS.index(case["risk"])


def test_negated_words_are_not_taken_as_evidence(auditor):
    s = auditor.state(auditor.start("A vendor model scores people who apply for loans. No logs are kept."))
    assert next(g for g in s["gaps"] if g["obligation"]["provision_id"] == "Art. 26(6)")["status"] == "missing"
