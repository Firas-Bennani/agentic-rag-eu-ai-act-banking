"""Deadlines and fines. They follow from the risk class, so code states them, not a model.

Each one carries a quote and goes through the same citation check as everything else.
"""

from auditor.schemas import Classification, Fact, Risk

STAFF_TRAINING = Fact(
    label="All AI systems",
    text="Staff who work with AI must be supported to understand it.",
    provision_id="Art. 4(1)",
    quote="shall take measures to support the development of AI literacy of their staff",
)
FINE_BANNED = Fact(
    label="Maximum fine",
    text="EUR 35 million or 7% of worldwide annual turnover, whichever is higher.",
    provision_id="Art. 99(3)",
    quote="administrative fines of up to EUR 35 000 000 or, if the offender is an undertaking, up to 7 %",
)
FINE_DUTIES = Fact(
    label="Maximum fine",
    text="EUR 15 million or 3% of worldwide annual turnover, whichever is higher, for breaking the main duties.",
    provision_id="Art. 99(4)",
    quote="administrative fines of up to EUR 15 000 000 or, if the offender is an undertaking, up to 3 %",
)
EXISTING_SYSTEMS = Fact(
    label="Systems already in use",
    text="A system in use before the deadline is covered only if its design changes significantly afterwards. "
    "Systems for public authorities have a separate deadline.",
    provision_id="Art. 111(2)",
    quote="only if, as from that date, those systems are subject to significant changes in their designs",
)


def _applies(text: str, quote: str) -> Fact:
    return Fact(label="Applies from", text=text, provision_id="Art. 113", quote=quote)


def facts_for(c: Classification) -> list[Fact]:
    if c.risk == Risk.PROHIBITED:
        return [
            _applies("2 February 2025: already banned.", "Chapters I and II shall apply from 2 February 2025"),
            FINE_BANNED,
        ]
    if c.risk == Risk.HIGH:
        cited = {k.provision_id for k in c.claims}
        if any(i.startswith("Annex III") for i in cited):
            when = _applies(
                "2 December 2027",
                "2 December 2027 as regards AI systems classified as high-risk pursuant to Article 6(2) and Annex III",
            )
        else:
            when = _applies(
                "2 August 2028 for AI in regulated products",
                "2 August 2028 as regards AI systems classified as high-risk pursuant to Article 6(1) and Annex I",
            )
        return [when, EXISTING_SYSTEMS, FINE_DUTIES]
    if c.risk == Risk.TRANSPARENCY:
        return [_applies("2 August 2026: already in force.", "It shall apply from 2 August 2026"), FINE_DUTIES]
    if c.risk == Risk.MINIMAL:
        return [STAFF_TRAINING]
    return []
