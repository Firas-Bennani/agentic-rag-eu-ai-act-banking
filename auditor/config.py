from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # Any LangChain "provider:model" string works if its integration package is installed.
    # "rules" needs no key. "auto" uses the model when its key is set, and rules otherwise.
    mode: Literal["auto", "ai", "rules"] = "auto"
    llm_model: str = "google_genai:gemini-3.5-flash-lite"
    llm_timeout_s: int = 90
    llm_requests_per_minute: float = 8  # free tiers are strict; raise it on a paid plan
    google_api_key: str = ""
    openai_api_key: str = ""
    # Prices are optional: without them the evaluation reports tokens, not money.
    price_input_per_mtok: float | None = None
    price_output_per_mtok: float | None = None

    dense_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    search_mode: Literal["auto", "hybrid", "keyword"] = "auto"  # auto: keyword only if the models cannot load
    top_k: int = 8
    max_revisions: int = 2
    max_description_chars: int = 6000

    corpus_path: Path = ROOT / "data" / "ai_act.json"
    vectors_path: Path = ROOT / "data" / "vectors.npz"
    audits_db: Path = ROOT / "data" / "audits.sqlite"
    api_key: str = ""  # when set, the HTTP API requires it in X-API-Key
    max_ai_audits_per_day: int = 40  # shared by all visitors, so a public demo cannot drain the key

    @property
    def use_ai(self) -> bool:
        if self.mode != "auto":
            return self.mode == "ai"
        provider = self.llm_model.split(":")[0]
        keys = {"google_genai": self.google_api_key, "openai": self.openai_api_key}
        return bool(keys.get(provider, ""))


settings = Settings()
