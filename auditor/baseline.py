"""Basic RAG, for comparison: one vector search, one prompt, no checks."""

from auditor import prompts
from auditor.llm import LLM
from auditor.retrieval import Retriever
from auditor.schemas import Classification
from auditor.workflow import show


def classify(retriever: Retriever, llm: LLM, description: str) -> tuple[Classification, dict[str, int]]:
    provisions = retriever.dense(description)
    return llm.structured(prompts.BASELINE, f"{description}\n\nProvisions:\n{show(provisions)}", Classification)
