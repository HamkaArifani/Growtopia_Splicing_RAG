from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR = DATA_DIR / "eval"
INDEXES_DIR = PROJECT_ROOT / "indexes"
EVALUATION_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


def _is_kaggle() -> bool:
    """Return True when running inside a Kaggle notebook/script."""
    return os.getenv("RUNTIME_ENV", "").lower() == "kaggle" or Path(
        "/kaggle/working"
    ).exists()


def _load_secrets() -> None:
    """Populate ``os.environ`` from local ``.env`` or Kaggle Secrets."""
    # Local .env always takes precedence when present.
    load_dotenv(PROJECT_ROOT / ".env")

    if not _is_kaggle():
        return

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        client = UserSecretsClient()
        for key in _SECRET_KEYS:
            if not os.getenv(key):
                try:
                    os.environ[key] = client.get_secret(key)
                except Exception:
                    pass
    except Exception:
        # Kaggle secrets unavailable (e.g. local test); rely on .env/defaults.
        pass

_SECRET_KEYS = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_BASE_URL",
    "RAGAS_LLM_API_KEY",
    "NUSAGATE_API_KEY",
)


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value == "" else value


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = _env_str(name, str(default)).strip().lower()
    return value in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:

    runtime_env: str
    device_embedding: str

    openai_base_url: str
    openai_api_key: str
    openai_model: str
    llm_temperature: float
    llm_num_ctx: int
    llm_max_tokens: int
    strip_think_tags: bool

    # Embedding & chunking
    embedding_model: str
    chunking_mode: str
    chunk_size: int
    chunk_overlap: int

    # Retrieval
    retrieval_mode: str
    hybrid_lambda: float
    top_k: int
    similarity_threshold: float
    min_overlap_words: int

    # Guardrails / prompt
    max_query_length: int
    include_clickable_sources: bool

    # Wiki ingestion
    wiki_base_url: str
    wiki_api_url: str
    wiki_user_agent: str
    wiki_request_delay_sec: float

    # Evaluation 
    gemini_api_key: str
    ragas_llm_provider: str
    ragas_llm_base_url: str
    ragas_llm_api_key: str
    ragas_llm_model: str
    ragas_embedding_model: str

    # UI
    ui_title: str
    ui_show_debug_context: bool


def load_settings() -> Settings:
    """Load and return the current Settings from environment/secrets."""
    _load_secrets()
    return Settings(
        runtime_env=_env_str("RUNTIME_ENV", "local"),
        device_embedding=_env_str("DEVICE_EMBEDDING", "cpu"),
        openai_base_url=_env_str("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1"),
        openai_api_key=_env_str("OPENAI_API_KEY", "lm-studio"),
        openai_model=_env_str("OPENAI_MODEL", "Qwen3.5-4B-GGUF"),
        llm_temperature=_env_float("LLM_TEMPERATURE", 0.0),
        llm_num_ctx=_env_int("LLM_NUM_CTX", 2048),
        llm_max_tokens=_env_int("LLM_MAX_TOKENS", 512),
        strip_think_tags=_env_bool("STRIP_THINK_TAGS", True),
        embedding_model=_env_str("EMBEDDING_MODEL", "intfloat/e5-small-v2"),
        chunking_mode=_env_str("CHUNKING_MODE", "fixed"),
        chunk_size=_env_int("CHUNK_SIZE", 256),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 100),
        retrieval_mode=_env_str("RETRIEVAL_MODE", "hybrid"),
        hybrid_lambda=_env_float("HYBRID_LAMBDA", 0.35),
        top_k=_env_int("TOP_K", 3),
        similarity_threshold=_env_float("SIMILARITY_THRESHOLD", 0.20),
        min_overlap_words=_env_int("MIN_OVERLAP_WORDS", 5),
        max_query_length=_env_int("MAX_QUERY_LENGTH", 300),
        include_clickable_sources=_env_bool("INCLUDE_CLICKABLE_SOURCES", True),
        wiki_base_url=_env_str("WIKI_BASE_URL", "https://growtopiawiki.com/wiki/"),
        wiki_api_url=_env_str("WIKI_API_URL", "https://growtopiawiki.com/api.php"),
        wiki_user_agent=_env_str(
            "WIKI_USER_AGENT", "GrowtopiaSplicingRAG-AcademicProject/1.0"
        ),
        wiki_request_delay_sec=_env_float("WIKI_REQUEST_DELAY_SEC", 0.5),
        gemini_api_key=_env_str("GEMINI_API_KEY", ""),
        ragas_llm_provider=_env_str("RAGAS_LLM_PROVIDER", "gemini"),
        ragas_llm_base_url=_env_str("RAGAS_LLM_BASE_URL", ""),
        ragas_llm_api_key=_env_str(
            "RAGAS_LLM_API_KEY", _env_str("NUSAGATE_API_KEY", "")
        ),
        ragas_llm_model=_env_str("RAGAS_LLM_MODEL", "gemini-3.8-flash"),
        ragas_embedding_model=_env_str(
            "RAGAS_EMBEDDING_MODEL", "gemini-embedding-001"
        ),
        ui_title=_env_str("UI_TITLE", "Growtopia Splicing Recipe Assistant"),
        ui_show_debug_context=_env_bool("UI_SHOW_DEBUG_CONTEXT", True),
    )


settings = load_settings()
