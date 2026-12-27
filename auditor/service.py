from functools import lru_cache

from auditor.config import settings
from auditor.corpus import load
from auditor.llm import ChatLLM
from auditor.retrieval import Retriever
from auditor.rules import RuleEngine
from auditor.workflow import Auditor


@lru_cache(maxsize=1)
def get_auditor() -> Auditor:
    retriever = Retriever(load())
    return Auditor(retriever, ChatLLM() if settings.use_ai else RuleEngine(retriever.by_id))
