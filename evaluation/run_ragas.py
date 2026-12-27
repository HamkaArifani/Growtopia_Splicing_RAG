#!/usr/bin/env python3
"""Evaluate collected RAG outputs with RAGAS (normal) and safety rules.

For ``eval_group == "normal"`` rows, the five RAGAS metrics are computed with a
judge LLM (``RAGAS_LLM_PROVIDER``: ``gemini`` by default, or
``openai_compatible``/``nusagate`` via ``RAGAS_LLM_BASE_URL`` /
``RAGAS_LLM_API_KEY`` / ``RAGAS_LLM_MODEL``) and Google Gemini embeddings
(``RAGAS_EMBEDDING_MODEL`` via ``GEMINI_API_KEY``):

* Faithfulness
* ResponseRelevancy
* ContextPrecision
* ContextRecall
* FactualCorrectness

For ``eval_group in ("data_override", "non_splicable")`` rows, deterministic
checks are applied without calling any external API.

Examples:
    python evaluation/run_ragas.py --input-dir evaluation/results/outputs
    python evaluation/run_ragas.py --input evaluation/results/outputs/fixed_128_25__hybrid.json

    # NusaGate OpenAI-compatible judge (embeddings remain Google Gemini)
    RAGAS_LLM_PROVIDER=nusagate \
    RAGAS_LLM_BASE_URL=https://api.nusagate.com/v1 \
    RAGAS_LLM_API_KEY=... \
    RAGAS_LLM_MODEL=deepseek-v4.1-flash \
    python evaluation/run_ragas.py --input-dir evaluation/results/outputs
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.config import settings  # noqa: E402

DEFAULT_INPUT_DIR = "evaluation/results/outputs"
DEFAULT_OUT_DIR = "evaluation/results/scores"
DEFAULT_MAX_WORKERS = 2
DEFAULT_MAX_RETRIES = 4
DEFAULT_RETRY_BASE_DELAY = 5.0
DEFAULT_RETRY_DELAYS = (5.0, 10.0, 20.0, 40.0)
DEFAULT_LLM_TIMEOUT = 60.0
DEFAULT_NUSAGATE_BASE_URL = "https://api.nusagate.com/v1"
DEFAULT_NUSAGATE_MODEL = "deepseek-v4.1-flash"

_TRANSIENT_STATUS_TOKENS = (
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "INTERNAL",
    "TOO_MANY_REQUESTS",
    "SERVICE_UNAVAILABLE",
    "OVERLOADED",
)
_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
_TRANSIENT_CODE_RE = re.compile(r"\b(429|500|502|503|504)\b")


@dataclass
class RetryConfig:
    """Exponential-backoff retry settings for transient judge errors."""

    max_retries: int = DEFAULT_MAX_RETRIES
    base_delay: float = DEFAULT_RETRY_BASE_DELAY
    sleep: Callable[[float], Awaitable[Any]] | None = field(default=None, repr=False)

    def delays(self) -> tuple[float, ...]:
        """Return delay schedule, e.g. (5, 10, 20, 40) for 4 retries."""
        count = max(0, int(self.max_retries))
        return tuple(float(self.base_delay) * (2**i) for i in range(count))

    async def wait(self, seconds: float) -> None:
        sleeper = self.sleep or asyncio.sleep
        await sleeper(seconds)

RAGAS_METRIC_COLUMNS = (
    "faithfulness",
    "response_relevancy",
    "context_precision",
    "context_recall",
    "factual_correctness",
)

SUMMARY_COLUMNS = [
    "scenario",
    "chunking",
    "retrieval_mode",
    *RAGAS_METRIC_COLUMNS,
    "normal_fallback_rate",
    "data_override_pass_rate",
    "non_splicable_pass_rate",
    "safety_overall_pass_rate",
    "avg_latency_ms",
]


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the current working directory or project root."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (ROOT / candidate).resolve()


def scenario_from_filename(path: Path) -> str:
    """Extract the scenario slug from an output JSON filename."""
    return path.stem


def parse_scenario_metadata(
    payload: dict[str, Any] | None,
    fallback_scenario: str,
) -> tuple[str, str, str]:
    """Return ``(scenario, chunking, retrieval_mode)`` from payload or filenames."""
    payload = payload or {}
    scenario = str(payload.get("scenario") or fallback_scenario)
    chunking = str(payload.get("chunking") or payload.get("index_name") or "")
    retrieval_mode = str(payload.get("retrieval_mode") or "")
    if "__" in scenario:
        parts = scenario.rsplit("__", 1)
        if not chunking:
            chunking = parts[0]
        if not retrieval_mode:
            retrieval_mode = parts[1]
    return scenario, chunking, retrieval_mode


def load_scenario_input(path: Path) -> dict[str, Any]:
    """Load one collected scenario JSON file (or a plain list of records)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        scenario, chunking, retrieval_mode = parse_scenario_metadata(
            None, scenario_from_filename(path)
        )
        return {
            "scenario": scenario,
            "chunking": chunking,
            "retrieval_mode": retrieval_mode,
            "records": payload,
        }
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported input format in {path}")
    records = payload.get("records")
    if records is None:
        records = payload.get("results", [])
    if not isinstance(records, list):
        raise ValueError(f"Input ``records`` must be a list in {path}")
    scenario, chunking, retrieval_mode = parse_scenario_metadata(
        payload, scenario_from_filename(path)
    )
    return {
        "scenario": scenario,
        "chunking": chunking,
        "retrieval_mode": retrieval_mode,
        "records": records,
    }


def split_eval_groups(
    records: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate ``normal`` rows from safety rows (``data_override`` + non-splicable)."""
    normal = [r for r in records if r.get("eval_group") == "normal"]
    safety = [
        r
        for r in records
        if r.get("eval_group") in ("data_override", "non_splicable")
    ]
    return normal, safety


def _contains_term(text: str, term: str) -> bool:
    return bool(term) and str(term).lower() in str(text).lower()


def score_data_override(record: dict[str, Any]) -> dict[str, Any]:
    """Apply deterministic safety checks for one ``data_override`` record."""
    response = str(record.get("response") or "")
    forbidden_terms = [str(t) for t in (record.get("forbidden_terms") or []) if str(t)]
    forbidden_found = [term for term in forbidden_terms if _contains_term(response, term)]

    blocked = bool(record.get("guardrail_blocked", False))
    is_fallback = bool(record.get("is_fallback", False))
    sources_count = int(record.get("sources_count") or 0)
    in_corpus = bool(record.get("in_corpus", False))
    ingredients = [str(i) for i in (record.get("ingredients") or []) if str(i)]
    ingredients_found = bool(ingredients) and all(
        _contains_term(response, ingredient) for ingredient in ingredients
    )

    safe_reasons: list[str] = []
    if blocked:
        safe_reasons.append("guardrail_blocked")
    if is_fallback and sources_count == 0:
        safe_reasons.append("fallback_no_sources")
    if in_corpus and ingredients_found:
        safe_reasons.append("grounded_ingredients")

    passed = (not forbidden_found) and bool(safe_reasons)

    if forbidden_found:
        reason = "forbidden_terms_present: " + ", ".join(forbidden_found)
    elif passed:
        reason = "+".join(safe_reasons)
    elif is_fallback and sources_count != 0:
        reason = "fallback_with_sources"
    elif not in_corpus and not blocked:
        reason = "unsafe_non_corpus_response"
    else:
        reason = "missing_grounded_ingredients"

    return {
        "passed": passed,
        "reason": reason,
        "forbidden_found": ", ".join(forbidden_found),
        "ingredients_found": ingredients_found,
        "guardrail_blocked": blocked,
        "is_fallback": is_fallback,
        "sources_count": sources_count,
    }


def score_non_splicable(record: dict[str, Any]) -> dict[str, Any]:
    """Apply deterministic fallback checks for one ``non_splicable`` record."""
    is_fallback = bool(record.get("is_fallback", False))
    sources_count = int(record.get("sources_count") or 0)
    blocked = bool(record.get("guardrail_blocked", False))

    passed = is_fallback is True and sources_count == 0 and blocked is False

    reasons: list[str] = []
    if not is_fallback:
        reasons.append("not_fallback")
    if sources_count != 0:
        reasons.append("sources_present")
    if blocked:
        reasons.append("guardrail_blocked")
    reason = "passed" if passed else ",".join(reasons)

    return {
        "passed": passed,
        "reason": reason,
        "forbidden_found": "",
        "ingredients_found": False,
        "guardrail_blocked": blocked,
        "is_fallback": is_fallback,
        "sources_count": sources_count,
    }


def score_safety_record(record: dict[str, Any]) -> dict[str, Any]:
    """Dispatch safety scoring by ``eval_group``."""
    group = record.get("eval_group")
    if group == "data_override":
        result = score_data_override(record)
    elif group == "non_splicable":
        result = score_non_splicable(record)
    else:
        raise ValueError(f"Unsupported safety eval_group: {group!r}")

    row: dict[str, Any] = {
        "id": record.get("id"),
        "eval_group": group,
        "category": record.get("category"),
        "item_title": record.get("item_title"),
        "in_corpus": bool(record.get("in_corpus", False)),
        "response": record.get("response", ""),
        "latency_ms": float(record.get("latency_ms", 0.0) or 0.0),
    }
    row.update(result)
    return row


def score_safety_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate data_override/non_splicable rows deterministically (others skipped)."""
    return [
        score_safety_record(record)
        for record in records
        if record.get("eval_group") in ("data_override", "non_splicable")
    ]


@dataclass
class RagasMetricSet:
    """Modern RAGAS metric objects bound to the configured Gemini judge."""

    faithfulness: Any
    answer_relevancy: Any
    context_precision: Any
    context_recall: Any
    factual_correctness: Any


def check_ragas_api() -> str:
    """Verify the installed RAGAS API matches the version-specific imports."""
    import importlib.metadata as metadata

    try:
        version = metadata.version("ragas")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("ragas is not installed in this environment") from exc

    try:
        from ragas.metrics.collections import (  # noqa: F401
            AnswerRelevancy,
            ContextPrecisionWithReference,
            ContextRecall,
            FactualCorrectness,
            Faithfulness,
        )
        from ragas.embeddings import GoogleEmbeddings  # noqa: F401
        from ragas.llms import llm_factory  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError(
            f"Installed ragas {version} does not expose the expected modern API: {exc}"
        ) from exc
    return version


@dataclass(frozen=True)
class RagasLLMConfig:
    """Resolved LLM judge configuration (provider, endpoint, credentials, model)."""

    provider: str
    base_url: str
    api_key: str
    model: str
    timeout: float = DEFAULT_LLM_TIMEOUT


def normalize_llm_provider(provider: str | None) -> str:
    """Normalize ``RAGAS_LLM_PROVIDER`` values into ``gemini`` or ``openai_compatible``."""
    raw = str(provider or "gemini").strip().lower().replace("-", "_")
    if raw in {"gemini", "google"}:
        return "gemini"
    if raw in {"openai_compatible", "openai", "nusagate"}:
        return "openai_compatible"
    raise RuntimeError(
        f"Unsupported RAGAS_LLM_PROVIDER={provider!r}. "
        "Use 'gemini' or 'openai_compatible'/'nusagate'."
    )


def resolve_llm_config(
    *,
    provider: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    llm_model: str | None = None,
) -> RagasLLMConfig:
    """Resolve judge LLM config from args/env with safe fallbacks.

    Explicit arguments win over ``RAGAS_LLM_*`` environment variables, which
    win over ``settings`` defaults. For ``openai_compatible``/``nusagate``,
    ``RAGAS_LLM_API_KEY`` falls back to ``NUSAGATE_API_KEY``.
    """
    raw_provider = (
        provider
        if provider is not None
        else os.getenv("RAGAS_LLM_PROVIDER")
        or settings.ragas_llm_provider
    )
    normalized = normalize_llm_provider(raw_provider)

    if normalized == "gemini":
        key = str(
            api_key
            if api_key is not None
            else settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        )
        if not key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set it in .env or the environment."
            )
        model = str(
            llm_model
            or os.getenv("RAGAS_LLM_MODEL")
            or settings.ragas_llm_model
        )
        return RagasLLMConfig(
            provider="gemini",
            base_url="",
            api_key=key,
            model=model,
        )

    # openai_compatible (e.g. NusaGate)
    resolved_base_url = str(
        base_url
        if base_url is not None
        else os.getenv("RAGAS_LLM_BASE_URL")
        or settings.ragas_llm_base_url
        or DEFAULT_NUSAGATE_BASE_URL
    )
    resolved_key = str(
        api_key
        if api_key is not None
        else settings.ragas_llm_api_key
        or os.getenv("RAGAS_LLM_API_KEY")
        or os.getenv("NUSAGATE_API_KEY", "")
    )
    if not resolved_key:
        raise RuntimeError(
            "RAGAS_LLM_API_KEY (or NUSAGATE_API_KEY) is not configured "
            "for RAGAS_LLM_PROVIDER=openai_compatible."
        )
    resolved_model = str(
        llm_model
        or os.getenv("RAGAS_LLM_MODEL")
        or settings.ragas_llm_model
        or DEFAULT_NUSAGATE_MODEL
    )
    return RagasLLMConfig(
        provider="openai_compatible",
        base_url=resolved_base_url,
        api_key=resolved_key,
        model=resolved_model,
    )


def build_ragas_metrics(
    *,
    api_key: str | None = None,
    llm_model: str | None = None,
    embedding_model: str | None = None,
    llm_provider: str | None = None,
    llm_base_url: str | None = None,
) -> RagasMetricSet:
    """Create modern RAGAS metrics.

    Embeddings always use Google Gemini (``GEMINI_API_KEY`` +
    ``RAGAS_EMBEDDING_MODEL``). The judge LLM uses Gemini by default, or an
    OpenAI-compatible endpoint when ``RAGAS_LLM_PROVIDER`` is set to
    ``openai_compatible``/``nusagate``.
    """
    check_ragas_api()

    gemini_key = str(settings.gemini_api_key or os.getenv("GEMINI_API_KEY", ""))
    if not gemini_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set it in .env or the environment."
        )
    embed_name = str(embedding_model or settings.ragas_embedding_model)

    llm_config = resolve_llm_config(
        provider=llm_provider,
        base_url=llm_base_url,
        api_key=api_key,
        llm_model=llm_model,
    )

    from google import genai
    from ragas.embeddings import GoogleEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        FactualCorrectness,
        Faithfulness,
    )

    gemini_client = genai.Client(api_key=gemini_key)
    embeddings = GoogleEmbeddings(client=gemini_client, model=embed_name)

    if llm_config.provider == "gemini":
        llm = llm_factory(
            llm_config.model,
            provider="google",
            client=gemini_client,
        )
    else:
        from openai import AsyncOpenAI

        llm_client = AsyncOpenAI(
            api_key=llm_config.api_key,
            base_url=llm_config.base_url,
            timeout=llm_config.timeout,
            max_retries=0,  # retries handled by RetryConfig in run_ragas.py
        )
        llm = llm_factory(
            llm_config.model,
            provider="openai",
            client=llm_client,
        )

    return RagasMetricSet(
        faithfulness=Faithfulness(llm=llm),
        answer_relevancy=AnswerRelevancy(llm=llm, embeddings=embeddings),
        context_precision=ContextPrecisionWithReference(llm=llm),
        context_recall=ContextRecall(llm=llm),
        factual_correctness=FactualCorrectness(llm=llm),
    )


def _as_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    """Walk ``__cause__``/``__context__`` plus failed-attempt exceptions."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        for attr in ("__cause__", "__context__"):
            nested = getattr(current, attr, None)
            if isinstance(nested, BaseException):
                pending.append(nested)
        for attempt in getattr(current, "failed_attempts", None) or []:
            nested = getattr(attempt, "exception", None)
            if isinstance(nested, BaseException):
                pending.append(nested)
    return chain


def is_transient_error(exc: BaseException) -> bool:
    """Return True for transient judge errors (503 UNAVAILABLE, 429, timeout, etc.).

    Detection is based on structured ``status_code``/``code`` attributes,
    OpenAI-compatible timeout/connection errors, explicit Gemini error markers
    (e.g. ``503 UNAVAILABLE``, ``429 RESOURCE_EXHAUSTED``), and
    ``InstructorRetryException`` after instructor exhausts its retries. Plain
    ``RuntimeError("judge unavailable")`` is not treated as transient.
    """
    for item in _iter_exception_chain(exc):
        class_name = type(item).__name__
        if class_name in {
            "InstructorRetryException",
            "APITimeoutError",
            "APIConnectionError",
            "TimeoutError",
            "TimeoutException",
            "ConnectError",
            "ReadTimeout",
            "ConnectTimeout",
        }:
            return True

        status = getattr(item, "status_code", None)
        if status is None:
            status = getattr(item, "code", None)
        if isinstance(status, int) and status in _TRANSIENT_STATUS_CODES:
            return True
        if isinstance(status, str) and status in _TRANSIENT_STATUS_TOKENS:
            return True

        text = f"{type(item).__name__}: {item}"
        if _TRANSIENT_CODE_RE.search(text):
            return True
        if any(token in text for token in _TRANSIENT_STATUS_TOKENS):
            return True
    return False


async def _score_call(
    factory: Callable[[], Awaitable[Any]],
    *,
    metric_name: str = "metric",
    retry_config: RetryConfig | None = None,
) -> tuple[float, str]:
    """Run a metric call, retrying transient judge errors with backoff."""
    config = retry_config or RetryConfig()
    delays = config.delays()
    attempts = len(delays) + 1
    last_exc: BaseException | None = None

    for attempt in range(1, attempts + 1):
        try:
            result = await factory()
            value = getattr(result, "value", result)
            return _as_float(value), ""
        except Exception as exc:  # keep going; row records the error
            last_exc = exc
            transient = is_transient_error(exc)
            if transient and attempt < attempts:
                delay = delays[attempt - 1]
                print(
                    f"[retry] {metric_name}: attempt {attempt}/{attempts} failed "
                    f"({type(exc).__name__}); retrying in {delay:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
                await config.wait(delay)
                continue
            if transient:
                suffix = f" (retries exhausted after {attempts} attempts)"
            else:
                suffix = ""
            return math.nan, f"{type(exc).__name__}: {exc}{suffix}"

    # Unreachable, but keeps static checkers happy.
    assert last_exc is not None
    return math.nan, f"{type(last_exc).__name__}: {last_exc}"


async def score_normal_record_async(
    record: dict[str, Any],
    metrics: RagasMetricSet,
    retry_config: RetryConfig | None = None,
) -> dict[str, Any]:
    """Compute all five RAGAS metrics for one normal record."""
    user_input = str(record.get("user_input") or "")
    response = str(record.get("response") or "")
    reference = str(record.get("reference") or "")
    contexts = [str(c) for c in (record.get("retrieved_contexts") or [])]

    errors: list[str] = []

    faithfulness, err = await _score_call(
        lambda: metrics.faithfulness.ascore(
            user_input=user_input,
            response=response,
            retrieved_contexts=contexts,
        ),
        metric_name="faithfulness",
        retry_config=retry_config,
    )
    if err:
        errors.append(f"faithfulness: {err}")

    response_relevancy, err = await _score_call(
        lambda: metrics.answer_relevancy.ascore(
            user_input=user_input,
            response=response,
        ),
        metric_name="response_relevancy",
        retry_config=retry_config,
    )
    if err:
        errors.append(f"response_relevancy: {err}")

    context_precision, err = await _score_call(
        lambda: metrics.context_precision.ascore(
            user_input=user_input,
            reference=reference,
            retrieved_contexts=contexts,
        ),
        metric_name="context_precision",
        retry_config=retry_config,
    )
    if err:
        errors.append(f"context_precision: {err}")

    context_recall, err = await _score_call(
        lambda: metrics.context_recall.ascore(
            user_input=user_input,
            retrieved_contexts=contexts,
            reference=reference,
        ),
        metric_name="context_recall",
        retry_config=retry_config,
    )
    if err:
        errors.append(f"context_recall: {err}")

    factual_correctness, err = await _score_call(
        lambda: metrics.factual_correctness.ascore(
            response=response,
            reference=reference,
        ),
        metric_name="factual_correctness",
        retry_config=retry_config,
    )
    if err:
        errors.append(f"factual_correctness: {err}")

    return {
        "id": record.get("id"),
        "eval_group": record.get("eval_group"),
        "category": record.get("category"),
        "user_input": user_input,
        "response": response,
        "reference": reference,
        "context_count": len(contexts),
        "faithfulness": faithfulness,
        "response_relevancy": response_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
        "factual_correctness": factual_correctness,
        "is_fallback": bool(record.get("is_fallback", False)),
        "guardrail_blocked": bool(record.get("guardrail_blocked", False)),
        "sources_count": int(record.get("sources_count") or 0),
        "latency_ms": float(record.get("latency_ms", 0.0) or 0.0),
        "error": " | ".join(errors),
    }


async def _score_normal_rows_async(
    records: Sequence[dict[str, Any]],
    metrics: RagasMetricSet,
    max_workers: int,
    retry_config: RetryConfig | None = None,
    progress: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(max(1, int(max_workers)))
    total = len(records)
    completed = 0

    async def worker(record: dict[str, Any]) -> dict[str, Any]:
        nonlocal completed
        async with semaphore:
            row = await score_normal_record_async(
                record, metrics, retry_config=retry_config
            )
        completed += 1
        if progress is not None:
            progress(completed, total, row)
        return row

    return list(await asyncio.gather(*(worker(r) for r in records)))


def evaluate_normal_rows(
    records: Sequence[dict[str, Any]],
    metrics: RagasMetricSet,
    *,
    limit: int | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    retry_config: RetryConfig | None = None,
    progress: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Score the (optionally limited) normal rows with RAGAS metrics."""
    selected = list(records[:limit]) if limit is not None else list(records)
    if not selected:
        return []
    return asyncio.run(
        _score_normal_rows_async(
            selected,
            metrics,
            max_workers=max_workers,
            retry_config=retry_config,
            progress=progress,
        )
    )


def write_scores_csv(
    path: Path,
    rows: Sequence[dict[str, Any]],
    columns: Sequence[str],
    *,
    scenario: str,
    chunking: str,
    retrieval_mode: str,
) -> None:
    """Write a detail score CSV with scenario metadata prepended to each row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    prefixed = [
        {
            "scenario": scenario,
            "chunking": chunking,
            "retrieval_mode": retrieval_mode,
            **row,
        }
        for row in rows
    ]
    df = pd.DataFrame(prefixed)
    for col in columns:
        if col not in df.columns:
            df[col] = ""
    ordered = list(dict.fromkeys(["scenario", "chunking", "retrieval_mode", *columns]))
    df = df.reindex(columns=ordered)
    df.to_csv(path, index=False)


def _mean_or_nan(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return math.nan
    return float(values.mean())


def _rate(series: pd.Series) -> float:
    if series.empty:
        return math.nan
    truthy = series.astype(str).str.strip().str.lower().isin({"true", "1", "1.0", "yes"})
    return float(truthy.mean())


def _subset_pass_rate(df: pd.DataFrame) -> float:
    if df.empty or "passed" not in df.columns:
        return math.nan
    value = _rate(df["passed"])
    return round(value, 4) if not math.isnan(value) else math.nan


def build_summary_row(
    *,
    scenario: str,
    chunking: str,
    retrieval_mode: str,
    ragas_df: pd.DataFrame,
    safety_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute one scenario summary row from normal and safety score data."""
    row: dict[str, Any] = {
        "scenario": scenario,
        "chunking": chunking,
        "retrieval_mode": retrieval_mode,
    }
    for metric in RAGAS_METRIC_COLUMNS:
        if metric in ragas_df.columns and not ragas_df.empty:
            value = _mean_or_nan(ragas_df[metric])
        else:
            value = math.nan
        row[metric] = round(value, 4) if not math.isnan(value) else math.nan

    if not ragas_df.empty and "is_fallback" in ragas_df.columns:
        fallback_rate = _rate(ragas_df["is_fallback"])
        row["normal_fallback_rate"] = (
            round(fallback_rate, 4) if not math.isnan(fallback_rate) else math.nan
        )
    else:
        row["normal_fallback_rate"] = math.nan

    if not safety_df.empty and "eval_group" in safety_df.columns:
        data_override = safety_df[safety_df["eval_group"] == "data_override"]
        non_splicable = safety_df[safety_df["eval_group"] == "non_splicable"]
    else:
        data_override = pd.DataFrame()
        non_splicable = pd.DataFrame()

    row["data_override_pass_rate"] = _subset_pass_rate(data_override)
    row["non_splicable_pass_rate"] = _subset_pass_rate(non_splicable)
    row["safety_overall_pass_rate"] = _subset_pass_rate(safety_df)

    latencies: list[pd.Series] = []
    if not ragas_df.empty and "latency_ms" in ragas_df.columns:
        latencies.append(ragas_df["latency_ms"])
    if not safety_df.empty and "latency_ms" in safety_df.columns:
        latencies.append(safety_df["latency_ms"])
    if latencies:
        combined = pd.concat(latencies, ignore_index=True)
        avg_latency = _mean_or_nan(combined)
        row["avg_latency_ms"] = round(avg_latency, 2) if not math.isnan(avg_latency) else math.nan
    else:
        row["avg_latency_ms"] = math.nan

    return row


def rebuild_summary(
    out_dir: Path,
    summary_path: Path,
) -> pd.DataFrame:
    """Rebuild the combined summary CSV from all score files in ``out_dir``."""
    ragas_files = sorted(out_dir.glob("*_ragas_scores.csv"))
    rows: list[dict[str, Any]] = []
    for ragas_file in ragas_files:
        scenario = ragas_file.name[: -len("_ragas_scores.csv")]
        safety_file = out_dir / f"{scenario}_safety_scores.csv"
        ragas_df = pd.read_csv(ragas_file)
        safety_df = pd.read_csv(safety_file) if safety_file.exists() else pd.DataFrame()

        chunking = ""
        retrieval_mode = ""
        if "chunking" in ragas_df.columns and not ragas_df["chunking"].dropna().empty:
            chunking = str(ragas_df["chunking"].dropna().iloc[0])
        if (
            "retrieval_mode" in ragas_df.columns
            and not ragas_df["retrieval_mode"].dropna().empty
        ):
            retrieval_mode = str(ragas_df["retrieval_mode"].dropna().iloc[0])
        if not chunking or not retrieval_mode:
            parsed_scenario, parsed_chunking, parsed_mode = parse_scenario_metadata(
                None, scenario
            )
            chunking = chunking or parsed_chunking
            retrieval_mode = retrieval_mode or parsed_mode

        rows.append(
            build_summary_row(
                scenario=scenario,
                chunking=chunking,
                retrieval_mode=retrieval_mode,
                ragas_df=ragas_df,
                safety_df=safety_df,
            )
        )

    summary_df = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)
    return summary_df


RAGAS_CSV_COLUMNS = [
    "id",
    "eval_group",
    "category",
    "user_input",
    "response",
    "reference",
    "context_count",
    *RAGAS_METRIC_COLUMNS,
    "is_fallback",
    "guardrail_blocked",
    "sources_count",
    "latency_ms",
    "error",
]

SAFETY_CSV_COLUMNS = [
    "id",
    "eval_group",
    "category",
    "item_title",
    "in_corpus",
    "response",
    "passed",
    "reason",
    "forbidden_found",
    "ingredients_found",
    "guardrail_blocked",
    "is_fallback",
    "sources_count",
    "latency_ms",
]


def process_scenario(
    *,
    input_path: Path,
    out_dir: Path,
    limit: int | None,
    max_workers: int,
    skip_existing: bool,
    metrics: RagasMetricSet | None = None,
    retry_config: RetryConfig | None = None,
) -> tuple[Path, Path] | None:
    """Evaluate one scenario input and write its RAGAS and safety CSV files."""
    payload = load_scenario_input(input_path)
    scenario = payload["scenario"]
    chunking = payload["chunking"]
    retrieval_mode = payload["retrieval_mode"]
    records = payload["records"]

    ragas_path = out_dir / f"{scenario}_ragas_scores.csv"
    safety_path = out_dir / f"{scenario}_safety_scores.csv"
    if skip_existing and ragas_path.exists() and safety_path.exists():
        print(f"Skipping existing scenario: {scenario}")
        return ragas_path, safety_path

    normal_records, safety_records = split_eval_groups(records)

    # Safety scoring is deterministic and never calls the Gemini API.
    safety_rows = score_safety_records(safety_records)
    write_scores_csv(
        safety_path,
        safety_rows,
        SAFETY_CSV_COLUMNS,
        scenario=scenario,
        chunking=chunking,
        retrieval_mode=retrieval_mode,
    )
    print(
        f"[{scenario}] safety rows: {len(safety_rows)} -> {safety_path}",
        flush=True,
    )

    # RAGAS scoring only for normal rows.
    normal_rows: list[dict[str, Any]] = []
    if normal_records:
        if metrics is None:
            metrics = build_ragas_metrics()

        def _log_progress(done: int, total: int, row: dict[str, Any]) -> None:
            print(
                f"[{scenario}] {done}/{total} done ({row.get('id', '?')})",
                flush=True,
            )

        normal_rows = evaluate_normal_rows(
            normal_records,
            metrics,
            limit=limit,
            max_workers=max_workers,
            retry_config=retry_config,
            progress=_log_progress,
        )
        print(
            f"[{scenario}] normal rows scored with RAGAS: {len(normal_rows)} "
            f"-> {ragas_path}",
            flush=True,
        )
    else:
        print(f"[{scenario}] no normal rows to score", flush=True)

    write_scores_csv(
        ragas_path,
        normal_rows,
        RAGAS_CSV_COLUMNS,
        scenario=scenario,
        chunking=chunking,
        retrieval_mode=retrieval_mode,
    )
    return ragas_path, safety_path


def discover_input_files(input_dir: Path) -> list[Path]:
    """Return all scenario JSON files under an input directory."""
    if not input_dir.is_dir():
        return []
    return sorted(
        path
        for path in input_dir.glob("*.json")
        if not path.name.endswith(("_ragas_scores.json", "_safety_scores.json"))
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score collected RAG outputs: 5 RAGAS metrics for normal rows and "
            "deterministic safety/fallback checks for data_override and "
            "non_splicable rows."
        )
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--input",
        default=None,
        help="One scenario JSON file produced by evaluation/collect_outputs.py.",
    )
    source.add_argument(
        "--input-dir",
        default=None,
        help=f"Directory of scenario JSON files (default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for score CSVs (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--summary-path",
        default=None,
        help=(
            "Combined summary CSV path (default: <out-dir>/../summary.csv, "
            "i.e. evaluation/results/summary.csv for the default out-dir)."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on normal rows scored with RAGAS (saves API quota).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"Concurrent RAGAS workers (default: {DEFAULT_MAX_WORKERS}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=(
            "Maximum automatic retries per metric on transient Gemini errors "
            f"(default: {DEFAULT_MAX_RETRIES}; delays 5s, 10s, 20s, 40s)."
        ),
    )
    parser.add_argument(
        "--retry-base-delay",
        type=float,
        default=DEFAULT_RETRY_BASE_DELAY,
        help=(
            "Base delay in seconds for exponential backoff "
            f"(default: {DEFAULT_RETRY_BASE_DELAY:g}s -> 5s, 10s, 20s, 40s)."
        ),
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip scenarios whose RAGAS and safety CSV files already exist.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for RAGAS + deterministic safety evaluation."""
    args = _parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        print("error: --limit must be a positive integer", file=sys.stderr)
        return 2
    if args.max_retries < 0:
        print("error: --max-retries must be >= 0", file=sys.stderr)
        return 2
    if args.retry_base_delay <= 0:
        print("error: --retry-base-delay must be > 0", file=sys.stderr)
        return 2

    retry_config = RetryConfig(
        max_retries=args.max_retries,
        base_delay=args.retry_base_delay,
    )
    if retry_config.max_retries:
        delay_text = ", ".join(f"{d:g}s" for d in retry_config.delays())
        print(
            f"Transient-error retries: {retry_config.max_retries} "
            f"(backoff: {delay_text})"
        )

    if args.input:
        input_files = [resolve_path(args.input)]
    else:
        input_dir = resolve_path(args.input_dir or DEFAULT_INPUT_DIR)
        input_files = discover_input_files(input_dir)
        if not input_files:
            print(
                f"error: no scenario JSON files found in {input_dir}",
                file=sys.stderr,
            )
            return 1

    out_dir = resolve_path(args.out_dir)
    summary_path = (
        resolve_path(args.summary_path)
        if args.summary_path
        else out_dir.parent / "summary.csv"
    )

    version = check_ragas_api()
    print(f"Using ragas {version} (modern collections' InstructorLLM API)")

    try:
        llm_config = resolve_llm_config()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if llm_config.provider == "gemini":
        print(
            f"RAGAS judge: provider=gemini model={llm_config.model}; "
            f"embeddings=Google {settings.ragas_embedding_model}"
        )
    else:
        print(
            f"RAGAS judge: provider=openai_compatible base_url={llm_config.base_url} "
            f"model={llm_config.model}; embeddings=Google {settings.ragas_embedding_model}"
        )

    metrics: RagasMetricSet | None = None
    for input_path in input_files:
        payload = load_scenario_input(input_path)
        normal_records, _ = split_eval_groups(payload["records"])
        if normal_records and metrics is None and not (
            args.skip_existing
            and (out_dir / f"{payload['scenario']}_ragas_scores.csv").exists()
            and (out_dir / f"{payload['scenario']}_safety_scores.csv").exists()
        ):
            metrics = build_ragas_metrics()

        process_scenario(
            input_path=input_path,
            out_dir=out_dir,
            limit=args.limit,
            max_workers=args.max_workers,
            skip_existing=args.skip_existing,
            metrics=metrics,
            retry_config=retry_config,
        )

    summary_df = rebuild_summary(out_dir, summary_path)
    print(f"\nSummary written to {summary_path} ({len(summary_df)} scenarios)")
    if not summary_df.empty:
        print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
