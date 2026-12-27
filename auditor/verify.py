"""Deterministic citation checker. No LLM: a quote is in the law or it is not."""

import re

from auditor.schemas import Claim, Provision

MIN_QUOTE_CHARS = 20


def normalize(text: str) -> str:
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "\u00ad": ""}))
    text = re.sub(r"(?<=\w)-\s+(?=\w)", "-", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def contains(source: str, quote: str) -> bool:
    q = normalize(quote).strip(" .;,\"'")
    return len(q) >= MIN_QUOTE_CHARS and q in normalize(source)


def problem(claim: Claim, provisions: dict[str, Provision], allowed: set[str] | None = None) -> str | None:
    """Return why a claim fails, or None if its citation is genuine."""
    p = provisions.get(claim.provision_id)
    if p is None:
        return f"{claim.provision_id} does not exist in the AI Act text"
    if allowed is not None and p.id not in allowed:
        return f"{p.id} was not retrieved for this audit"
    if not contains(p.text, claim.quote):
        return f"The quote is not in {p.id}"
    return None
