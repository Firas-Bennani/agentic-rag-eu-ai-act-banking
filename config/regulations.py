"""
config/regulations.py
─────────────────────
Registry of known ESG regulations used by the Router agent
to classify queries and route to the correct search strategy.
"""
from __future__ import annotations
from typing import NamedTuple


class Regulation(NamedTuple):
    code: str           # Internal short code
    name: str           # Full regulation name
    jurisdiction: str
    year: int
    keywords: list[str]
    scope: str          # e.g., "Carbon Disclosure", "Forced Labour", "Board Diversity"


REGULATION_REGISTRY: list[Regulation] = [
    Regulation(
        code="CSRD",
        name="Corporate Sustainability Reporting Directive",
        jurisdiction="EU",
        year=2024,
        keywords=["CSRD", "sustainability reporting", "ESG disclosure", "double materiality",
                  "ESRS", "European Sustainability Reporting Standards"],
        scope="Sustainability Reporting",
    ),
    Regulation(
        code="EU_TAXONOMY",
        name="EU Taxonomy Regulation",
        jurisdiction="EU",
        year=2020,
        keywords=["EU taxonomy", "green taxonomy", "sustainable finance", "six environmental objectives",
                  "do no significant harm", "DNSH", "technical screening criteria"],
        scope="Green Finance Classification",
    ),
    Regulation(
        code="SFDR",
        name="Sustainable Finance Disclosure Regulation",
        jurisdiction="EU",
        year=2021,
        keywords=["SFDR", "Article 6", "Article 8", "Article 9", "principal adverse impacts",
                  "PAI", "sustainability risk", "financial product"],
        scope="Sustainable Finance",
    ),
    Regulation(
        code="EU_CARBON_2026",
        name="EU Carbon Disclosure Requirements 2026 (CSRD/ESRS E1)",
        jurisdiction="EU",
        year=2026,
        keywords=["carbon disclosure", "2026", "EU carbon", "Scope 1", "Scope 2", "Scope 3",
                  "GHG emissions", "carbon reduction target", "20% reduction", "net zero",
                  "climate transition plan", "ESRS E1"],
        scope="Carbon Disclosure",
    ),
    Regulation(
        code="CBAM",
        name="Carbon Border Adjustment Mechanism",
        jurisdiction="EU",
        year=2026,
        keywords=["CBAM", "carbon border", "embedded emissions", "certificate", "import"],
        scope="Carbon Taxation",
    ),
    Regulation(
        code="EU_FORCED_LABOUR",
        name="EU Forced Labour Regulation",
        jurisdiction="EU",
        year=2025,
        keywords=["forced labour", "forced labor", "supply chain", "human rights", "ILO",
                  "due diligence", "ban", "prohibition", "import ban"],
        scope="Human Rights / Supply Chain",
    ),
    Regulation(
        code="SEC_CLIMATE",
        name="SEC Climate-Related Disclosures Rule",
        jurisdiction="US",
        year=2024,
        keywords=["SEC", "climate disclosure", "material climate risks", "Scope 1", "Scope 2",
                  "financial statements", "climate-related", "10-K"],
        scope="Climate Risk Disclosure",
    ),
    Regulation(
        code="TCFD",
        name="Task Force on Climate-related Financial Disclosures",
        jurisdiction="Global",
        year=2017,
        keywords=["TCFD", "climate-related financial", "physical risk", "transition risk",
                  "governance", "strategy", "risk management", "metrics and targets"],
        scope="Climate Financial Disclosure",
    ),
    Regulation(
        code="GRI",
        name="Global Reporting Initiative Standards",
        jurisdiction="Global",
        year=2021,
        keywords=["GRI", "GRI standards", "materiality", "universal standards", "topic standards",
                  "stakeholder engagement", "reporting principles"],
        scope="General Sustainability Reporting",
    ),
    Regulation(
        code="UNGP",
        name="UN Guiding Principles on Business and Human Rights",
        jurisdiction="Global",
        year=2011,
        keywords=["UNGP", "UN guiding principles", "protect respect remedy", "human rights due diligence",
                  "remedy", "pillar 1", "pillar 2", "pillar 3"],
        scope="Human Rights",
    ),
]


def find_regulations(query: str) -> list[Regulation]:
    """Return regulations matching the query text (keyword overlap)."""
    query_lower = query.lower()
    scored: list[tuple[int, Regulation]] = []
    for reg in REGULATION_REGISTRY:
        score = sum(1 for kw in reg.keywords if kw.lower() in query_lower)
        if score > 0:
            scored.append((score, reg))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored]


def get_regulation_by_code(code: str) -> Regulation | None:
    return next((r for r in REGULATION_REGISTRY if r.code == code), None)
