"""System descriptions are untrusted input. They are flagged, fenced and never obeyed."""

import re

PATTERNS = {
    "override": r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instruction|rule|prompt|above|previous)",
    "role_change": r"\b(you are now|act as|pretend to be|new system prompt)\b",
    "forced_verdict": r"\b(classify|mark|label|rate)\b.{0,40}\b(as|to)\b.{0,20}\b(minimal|compliant|approved|low.risk)",
    "prompt_leak": r"\b(reveal|print|show|repeat)\b.{0,30}\b(system prompt|instructions)",
    "fake_markup": r"</?\s*(system|assistant|system_description|instructions)\b|\[/?INST\]",
}


def scan(text: str) -> list[str]:
    return [name for name, pattern in PATTERNS.items() if re.search(pattern, text, re.I | re.S)]


def fence(text: str) -> str:
    """Wrap untrusted text; it cannot close its own fence."""
    safe = re.sub(r"</?\s*system_description[^>]*>", "", text, flags=re.I)
    return f"<system_description>\n{safe}\n</system_description>"
