import os
from functools import cached_property
from typing import Protocol, TypeVar

from pydantic import BaseModel

from auditor.config import settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model failed or broke its contract. Callers must abstain, never invent."""


def _status(e: BaseException | None) -> str:
    """The HTTP status, such as 429 for a used-up quota. Never the message, which could hold private data."""
    while e is not None:
        for name in ("status_code", "code"):
            if isinstance(getattr(e, name, None), int):
                return f" {getattr(e, name)}"
        e = e.__cause__
    return ""


class LLM(Protocol):
    name: str

    def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, dict[str, int]]: ...


class ChatLLM:
    @property
    def name(self) -> str:
        return settings.llm_model.split(":", 1)[-1]

    @cached_property
    def _model(self):
        from langchain.chat_models import init_chat_model
        from langchain_core.rate_limiters import InMemoryRateLimiter

        for variable, key in (("GOOGLE_API_KEY", settings.google_api_key), ("OPENAI_API_KEY", settings.openai_api_key)):
            if key:
                os.environ.setdefault(variable, key)
        limiter = InMemoryRateLimiter(requests_per_second=settings.llm_requests_per_minute / 60, max_bucket_size=4)
        return init_chat_model(settings.llm_model, timeout=settings.llm_timeout_s, max_retries=6, rate_limiter=limiter)

    def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, dict[str, int]]:
        try:
            chain = self._model.with_structured_output(schema, include_raw=True)
            result = chain.invoke([("system", system), ("user", user)])
        except Exception as e:
            raise LLMError(f"{type(e).__name__}{_status(e)} from {settings.llm_model}") from e
        if result["parsed"] is None:
            raise LLMError(f"{settings.llm_model} returned an invalid {schema.__name__}")
        usage = getattr(result["raw"], "usage_metadata", None) or {}
        return result["parsed"], {"in": usage.get("input_tokens", 0), "out": usage.get("output_tokens", 0)}
