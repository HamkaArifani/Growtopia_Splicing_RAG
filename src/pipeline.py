from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.config import INDEXES_DIR, PROJECT_ROOT, settings
from src.generation.llm_client import LLMClient
from src.generation.prompt_maker import build_prompt
from src.guardrails.input_guard import validate_input
from src.guardrails.output_guard import FALLBACK_MESSAGE, validate_output
from src.retrieval.post_processor import post_process
from src.retrieval.query_expander import expand_query
from src.retrieval.retriever import Retriever

_INDEX_ARTIFACTS = (
    "chunks.json",
    "index_meta.json",
    "faiss.index",
    "bm25.pkl",
)

_TITLE_BOUNDARY_LEFT = r"(?<![A-Za-z0-9-])"
_TITLE_BOUNDARY_RIGHT = r"(?![A-Za-z0-9-])"
_QUERY_TITLE_OVERLAP_THRESHOLD = 0.75
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?\n]+")
_RECIPE_MARKER_RE = re.compile(
    r"\b(?:combine|combines|combined|combining|splicing|"
    r"spliced\s+from|crafted\s+(?:by|from)|made\s+(?:by|from))\b",
    re.IGNORECASE,
)


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens used for deterministic overlap scoring."""
    return _TOKEN_RE.findall(str(text or "").lower())


def _dedupe_source_candidates(
    sources: Iterable[dict[str, Any]],
) -> list[dict[str, str]]:
    """Flatten and deduplicate source candidates while preserving rank order."""
    seen: set[tuple[str, str]] = set()
    candidates: list[dict[str, str]] = []

    def add_source(source: Any) -> None:
        if not isinstance(source, dict):
            return
        title = str(source.get("title", "")).strip()
        url = str(source.get("url", "")).strip()
        if not title or not url:
            return
        key = (title, url)
        if key in seen:
            return
        seen.add(key)
        candidates.append({"title": title, "url": url})

    for item in sources:
        if not isinstance(item, dict):
            continue
        if item.get("title") and item.get("url"):
            add_source(item)
            continue
        nested = item.get("sources")
        if isinstance(nested, (list, tuple)):
            for source in nested:
                add_source(source)
    return candidates


def _find_title_occurrences(
    candidates: Sequence[dict[str, str]],
    text: str,
) -> dict[int, list[tuple[int, int]]]:
    """Find candidate titles in ``text``, longest-title-first and boundary-safe.

    Spans already consumed by a longer title are masked so shorter titles such
    as ``"Acid"`` are not detected inside ``"Acid-Washed Skinny Jeans"``.
    """
    if not str(text or "").strip():
        return {}

    occupied: list[tuple[int, int]] = []
    occurrences: dict[int, list[tuple[int, int]]] = {}
    order = sorted(
        range(len(candidates)),
        key=lambda idx: (-len(candidates[idx]["title"]), idx),
    )
    for idx in order:
        title = candidates[idx]["title"]
        pattern = re.compile(
            rf"{_TITLE_BOUNDARY_LEFT}{re.escape(title)}{_TITLE_BOUNDARY_RIGHT}",
            re.IGNORECASE,
        )
        matched_spans: list[tuple[int, int]] = []
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(not (end <= used_start or start >= used_end) for used_start, used_end in occupied):
                continue
            occupied.append((start, end))
            matched_spans.append((start, end))
        if matched_spans:
            occurrences[idx] = matched_spans
    return occurrences


def _is_subject_occurrence(answer: str, start: int) -> bool:
    """Return True when a title occurrence appears before recipe action words."""
    prefix_start = 0
    for boundary in _SENTENCE_BOUNDARY_RE.finditer(answer, 0, start):
        prefix_start = boundary.end()
    clause_prefix = answer[prefix_start:start]
    return _RECIPE_MARKER_RE.search(clause_prefix) is None


def filter_relevant_sources(
    sources: Sequence[dict[str, Any]],
    query: str,
    answer: str,
    is_fallback: bool = False,
    *,
    query_blocked: bool = False,
) -> list[dict[str, str]]:
    """Select only the source items that are actually answered.

    Multi-item chunks carry source metadata for every item in the chunk. This
    helper narrows the candidate list to the recipe target(s) mentioned in the
    cleaned answer and relevant to the user query, while preserving candidate
    rank order. Fallback or guardrail-blocked responses never return sources.
    """
    if is_fallback or query_blocked:
        return []

    cleaned_answer = str(answer or "").strip()
    if not cleaned_answer or cleaned_answer == FALLBACK_MESSAGE:
        return []

    candidates = _dedupe_source_candidates(sources)
    if not candidates:
        return []

    query_text = str(query or "")
    query_tokens = set(_tokenize(query_text))
    query_occurrences = _find_title_occurrences(candidates, query_text)
    answer_occurrences = _find_title_occurrences(candidates, cleaned_answer)

    def query_overlap(idx: int) -> float:
        title_tokens = set(_tokenize(candidates[idx]["title"]))
        if not title_tokens:
            return 0.0
        return len(title_tokens & query_tokens) / len(title_tokens)

    answer_match_meta: dict[int, dict[str, Any]] = {}
    for idx, spans in answer_occurrences.items():
        answer_match_meta[idx] = {
            "first_start": spans[0][0],
            "is_subject": any(
                _is_subject_occurrence(cleaned_answer, start) for start, _ in spans
            ),
        }

    selected: set[int] = set()

    # (a) Answer match + query relevance (exact title phrase or high token overlap).
    relevant_answer_matches: list[tuple[int, bool]] = []
    for idx in sorted(
        answer_match_meta,
        key=lambda candidate_idx: (answer_match_meta[candidate_idx]["first_start"], candidate_idx),
    ):
        exact_query_match = bool(query_occurrences.get(idx))
        if exact_query_match or query_overlap(idx) >= _QUERY_TITLE_OVERLAP_THRESHOLD:
            relevant_answer_matches.append((idx, exact_query_match))

    if relevant_answer_matches:
        has_subject_match = any(
            answer_match_meta[idx]["is_subject"] for idx, _ in relevant_answer_matches
        )
        for idx, exact_query_match in relevant_answer_matches:
            if (
                not has_subject_match
                or answer_match_meta[idx]["is_subject"]
                or exact_query_match
            ):
                selected.add(idx)

    # (b) Answer matches, prioritizing recipe subjects over ingredients.
    if not selected and answer_match_meta:
        subject_matches = {
            idx
            for idx, meta in answer_match_meta.items()
            if meta["is_subject"]
        }
        if subject_matches:
            selected = subject_matches
        else:
            earliest = min(
                meta["first_start"] for meta in answer_match_meta.values()
            )
            selected = {
                idx
                for idx, meta in answer_match_meta.items()
                if meta["first_start"] == earliest
            }

    # (c) Last resort: one best token-overlap candidate against query + answer.
    if not selected:
        context_tokens = query_tokens | set(_tokenize(cleaned_answer))
        best_idx: int | None = None
        best_score = 0.0
        best_overlap = 0
        for idx, candidate in enumerate(candidates):
            title_tokens = set(_tokenize(candidate["title"]))
            if not title_tokens:
                continue
            overlap = len(title_tokens & context_tokens)
            if overlap == 0:
                continue
            score = overlap / len(title_tokens)
            if best_idx is None or (score, overlap) > (best_score, best_overlap):
                best_idx = idx
                best_score = score
                best_overlap = overlap
        if best_idx is not None:
            selected.add(best_idx)

    return [
        {"title": candidate["title"], "url": candidate["url"]}
        for idx, candidate in enumerate(candidates)
        if idx in selected
    ]


def _has_index_artifacts(path: Path) -> bool:
    return path.is_dir() and all((path / name).exists() for name in _INDEX_ARTIFACTS)


def _normalize_path(path: Path | str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        cwd_candidate = Path.cwd() / candidate
        candidate = cwd_candidate if cwd_candidate.exists() else PROJECT_ROOT / candidate
    return candidate.resolve()


def discover_index_dirs(base_dir: Path = INDEXES_DIR) -> list[Path]:
    """Return all directories containing complete index artifacts."""
    found: list[Path] = []
    base = Path(base_dir)
    if _has_index_artifacts(base):
        found.append(base.resolve())
    if base.is_dir():
        for child in sorted(base.iterdir(), key=lambda item: item.name):
            if child.is_dir() and _has_index_artifacts(child):
                resolved = child.resolve()
                if resolved not in found:
                    found.append(resolved)
    return found


def resolve_index_dir(index_dir: Path | str | None = None) -> Path:
    """Resolve the index directory, falling back to an existing subfolder.

    When ``index_dir`` is omitted, ``INDEXES_DIR`` from ``src/config.py`` is
    used if complete; otherwise an existing subfolder (preferring
    ``fixed_128_25``) is selected.
    """
    if index_dir is not None:
        resolved = _normalize_path(index_dir)
        if not _has_index_artifacts(resolved):
            raise FileNotFoundError(
                f"Missing index artifacts in {resolved}. Expected: "
                f"{', '.join(_INDEX_ARTIFACTS)}. Run `python -m src.indexing.indexer` first."
            )
        return resolved

    default_dir = Path(INDEXES_DIR)
    if _has_index_artifacts(default_dir):
        return default_dir.resolve()

    candidates = discover_index_dirs(default_dir)
    preferred = default_dir / "fixed_128_25"
    if preferred.is_dir() and _has_index_artifacts(preferred):
        return preferred.resolve()
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"No complete index found under {default_dir}. "
        "Run `python -m src.indexing.indexer` first."
    )


def format_answer_with_sources(
    answer: str,
    sources: Sequence[dict[str, str]],
    *,
    include_links: bool = True,
) -> str:
    """Append verified clickable Markdown source links to an answer.

    Fallback answers never receive links. Sources are deduplicated by
    ``(title, url)`` while preserving retrieval order.
    """
    clean_answer = str(answer or "").strip()
    if not include_links or not sources or clean_answer == FALLBACK_MESSAGE:
        return clean_answer

    seen: set[tuple[str, str]] = set()
    link_lines: list[str] = []
    for source in sources:
        if not isinstance(source, dict):
            continue
        title = str(source.get("title", "")).strip()
        url = str(source.get("url", "")).strip()
        if not title or not url:
            continue
        key = (title, url)
        if key in seen:
            continue
        seen.add(key)
        link_lines.append(f"- [{title}]({url})")

    if not link_lines:
        return clean_answer
    return f"{clean_answer}\n\nSources:\n" + "\n".join(link_lines)


def collect_sources(results: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Collect unique verified sources from post-processed retrieval results."""
    seen: set[tuple[str, str]] = set()
    collected: list[dict[str, str]] = []
    for result in results:
        for source in result.get("sources", []) or []:
            if not isinstance(source, dict):
                continue
            title = str(source.get("title", "")).strip()
            url = str(source.get("url", "")).strip()
            if not title or not url:
                continue
            key = (title, url)
            if key in seen:
                continue
            seen.add(key)
            collected.append({"title": title, "url": url})
    return collected


class RAGPipeline:
    """UI-agnostic production RAG orchestrator.

    Loads indexes once and exposes :meth:`run` for single-turn, stateless
    queries. Retrieval parameters can be overridden per query without
    reloading the index or embedding model.
    """

    def __init__(
        self,
        index_dir: Path | str | None = None,
        retrieval_mode: str | None = None,
        hybrid_lambda: float | None = None,
        top_k: int | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.index_dir = resolve_index_dir(index_dir)
        self.retrieval_mode = (retrieval_mode or settings.retrieval_mode).strip().lower()
        self.hybrid_lambda = (
            float(settings.hybrid_lambda) if hybrid_lambda is None else float(hybrid_lambda)
        )
        self.top_k = int(settings.top_k if top_k is None else top_k)
        self.retriever = Retriever(index_dir=self.index_dir)
        self.llm_client = llm_client or LLMClient(temperature=0.0)

    def warm_up(self) -> None:
        """Eagerly load the embedding model (used by cached UI startup)."""
        self.retriever._get_embedding_model()

    def _rejected_result(
        self,
        input_status: dict[str, Any],
        message: str,
        latency_ms: float,
        query: str,
    ) -> dict[str, Any]:
        return {
            "query": query,
            "expanded_query": "",
            "answer": message,
            "answer_with_sources": message,
            "sources": [],
            "retrieved_chunks": [],
            "guardrail_status": {
                "input": input_status,
                "output": {
                    "answer": "",
                    "raw_answer": "",
                    "is_fallback": False,
                    "status": "not_run",
                    "flags": [],
                },
                "blocked": True,
            },
            "latency_ms": latency_ms,
            "index_dir": str(self.index_dir),
            "retrieval_mode": self.retrieval_mode,
            "hybrid_lambda": self.hybrid_lambda,
            "top_k": self.top_k,
        }

    def run(
        self,
        query: str,
        *,
        retrieval_mode: str | None = None,
        hybrid_lambda: float | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Execute the full production RAG chain for one user query."""
        started = time.perf_counter()

        resolved_mode = (retrieval_mode or self.retrieval_mode).strip().lower()
        resolved_lambda = (
            self.hybrid_lambda if hybrid_lambda is None else float(hybrid_lambda)
        )
        resolved_top_k = self.top_k if top_k is None else int(top_k)

        # 1. Input guardrail.
        input_result = validate_input(query)
        input_status = input_result.to_dict()
        if not input_result.allowed:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return self._rejected_result(
                input_status,
                input_result.message or "Query rejected by input guardrail.",
                latency_ms,
                str(query or ""),
            )

        guarded_query = input_result.query

        # 2. Pre-retrieval query expansion.
        expanded_query = expand_query(guarded_query)

        # 3. Retrieval.
        raw_results = self.retriever.retrieve(
            expanded_query,
            mode=resolved_mode,
            top_k=resolved_top_k,
            lam=resolved_lambda,
        )

        # 4. Post-retrieval: dedupe, threshold, overlap merge, source union.
        retrieved_chunks = post_process(
            raw_results,
            similarity_threshold=settings.similarity_threshold,
            min_overlap_words=settings.min_overlap_words,
        )

        # 5. Prompt + generation + output guardrail.
        if not retrieved_chunks:
            raw_answer = ""
        else:
            prompt = build_prompt(guarded_query, retrieved_chunks)
            raw_answer = self.llm_client.generate(prompt)

        output_result = validate_output(raw_answer, context=retrieved_chunks)
        output_status = output_result.to_dict()

        # 6. Relevance-filtered sources and clickable link formatting.
        answer = output_result.answer
        candidates = collect_sources(retrieved_chunks)
        sources = filter_relevant_sources(
            candidates,
            guarded_query,
            answer,
            output_result.is_fallback,
        )
        answer_with_sources = format_answer_with_sources(
            answer,
            sources,
            include_links=settings.include_clickable_sources,
        )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "query": guarded_query,
            "expanded_query": expanded_query,
            "answer": answer,
            "answer_with_sources": answer_with_sources,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks,
            "guardrail_status": {
                "input": input_status,
                "output": output_status,
                "blocked": False,
            },
            "latency_ms": latency_ms,
            "index_dir": str(self.index_dir),
            "retrieval_mode": resolved_mode,
            "hybrid_lambda": resolved_lambda,
            "top_k": resolved_top_k,
        }


def run_pipeline(
    query: str,
    *,
    index_dir: Path | str | None = None,
    retrieval_mode: str | None = None,
    hybrid_lambda: float | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Convenience one-off pipeline call (creates a pipeline for this query)."""
    pipeline = RAGPipeline(
        index_dir=index_dir,
        retrieval_mode=retrieval_mode,
        hybrid_lambda=hybrid_lambda,
        top_k=top_k,
    )
    return pipeline.run(query)
