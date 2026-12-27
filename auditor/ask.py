"""Answers a question about the AI Act, with the same citation check as the audits."""

import re

from auditor import prompts, security
from auditor.llm import LLM, LLMError
from auditor.retrieval import Retriever
from auditor.schemas import Answer, LegalAnswer, Provision
from auditor.verify import problem

AUXILIARY = r"(?:can|could|may|must|should|shall|do|does|did|is|are|was|will|would|has|have|am)"
OPENER = re.compile(
    rf"^\W*(?:{AUXILIARY}|(?:what|which|who|when|where|why|how)(?:'s| {AUXILIARY}| (?:much|many|long)))\b", re.I
)
ASKING_WORD = re.compile(
    r"^\W*(?:what|which|who|when|where|why|how|est-ce|puis-je|peut-on|pouvons|dois-je|doit-on|quel\w*|quand|comment|"
    r"pourquoi|qui)\b",
    re.I,
)
PERSONAL_DATA = re.compile(
    r"\b(personal|clients?|customers?|users?|employees?|people|patients?)\W+(?:\w+\W+){0,2}(data|information|records)\b"
    r"|\b(data|information|records) (of|about|from) (?:\w+ ){0,2}(clients?|customers?|users?|employees?|people)\b"
    r"|\bgdpr\b|\brgpd\b|\bprivacy\b|\bdata protection\b|\bdonn[ée]es\b",
    re.I,
)
# The Act's own rules on training data and on its relation to data protection law.
DATA_RULES = ["Art. 2(7)", "Art. 10(1)", "Art. 10(2)", "Art. 10(3)", "Art. 4a(1)"]


def is_question(text: str) -> bool:
    """One short question, and not a description that happens to end with one."""
    text = text.strip()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    asks = [OPENER.match(s) or (ASKING_WORD.match(s) and s.rstrip().endswith("?")) for s in sentences]
    return bool(asks) and all(asks) and len(text) <= 400


def ask(retriever: Retriever, llm: LLM, question: str) -> LegalAnswer:
    personal_data = bool(PERSONAL_DATA.search(question))
    found: list[Provision] = retriever.get(DATA_RULES) if personal_data else []
    found = list({p.id: p for p in [*found, *retriever.hybrid(question)]}.values())
    result = LegalAnswer(personal_data=personal_data, related=[p.id for p in found[:6]])
    if llm.name == "rules":
        return result

    listing = "\n\n".join(f"[{p.id}] {p.title}\n{p.text}" for p in found)
    user = f"{security.fence(question)}\n\nProvisions:\n{listing}"
    try:
        answer, _ = llm.structured(prompts.ASK, user, Answer)
    except LLMError as e:
        result.error = str(e)
        return result
    shown = {p.id for p in found}
    result.claims = [c for c in answer.claims if problem(c, retriever.by_id, shown) is None]
    if answer.answered and result.claims:  # an answer without a genuine quote is not shown
        result.answer = answer.answer
    else:
        result.claims = []
    return result
