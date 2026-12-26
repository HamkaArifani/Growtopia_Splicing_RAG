from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.config import settings


def _dedupe_sources(sources: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Merge source metadata preserving order and removing duplicates."""
    seen: set[tuple[str, str]] = set()
    merged: list[dict[str, str]] = []
    for source in sources:
        if not isinstance(source, dict):
            continue
        title = str(source.get("title", ""))
        url = str(source.get("url", ""))
        key = (title, url)
        if key in seen:
            continue
        seen.add(key)
        merged.append({"title": title, "url": url})
    return merged


def deduplicate_results(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate chunks, keeping the highest-scoring occurrence."""
    best_by_key: dict[str, dict[str, Any]] = {}
    for result in results:
        chunk_id = str(result.get("id", "") or "").strip()
        text_key = re.sub(r"\s+", " ", str(result.get("text", ""))).strip().lower()
        key = chunk_id or text_key
        existing = best_by_key.get(key)
        if existing is None or float(result.get("score", 0.0)) > float(
            existing.get("score", 0.0)
        ):
            best_by_key[key] = dict(result)
    return sorted(
        best_by_key.values(), key=lambda item: float(item.get("score", 0.0)), reverse=True
    )


def threshold_results(
    results: Sequence[dict[str, Any]],
    similarity_threshold: float = settings.similarity_threshold,
) -> list[dict[str, Any]]:
    """Filter low-similarity dense/hybrid results while keeping BM25 results.

    BM25 raw scores are not bounded similarity values, so sparse results are
    retained without applying the cosine similarity threshold.
    """
    kept: list[dict[str, Any]] = []
    for result in results:
        is_sparse = (
            result.get("retrieval_mode") == "sparse"
            or result.get("score_type") == "bm25"
        )
        if is_sparse or float(result.get("score", 0.0)) >= similarity_threshold:
            kept.append(result)
    return kept


def _word_overlap(
    first_words: Sequence[str],
    second_words: Sequence[str],
    min_overlap_words: int,
) -> int:
    """Return the longest suffix/prefix word overlap >= min_overlap_words."""
    max_overlap = min(len(first_words), len(second_words))
    for size in range(max_overlap, min_overlap_words - 1, -1):
        if list(first_words[-size:]) == list(second_words[:size]):
            return size
    return 0


def _merge_two_results(
    first: dict[str, Any],
    second: dict[str, Any],
    overlap_words: int,
) -> dict[str, Any]:
    """Merge two ordered overlapping results without duplicating the overlap."""
    first_words = str(first.get("text", "")).split()
    second_words = str(second.get("text", "")).split()
    merged_text = " ".join(first_words + second_words[overlap_words:])

    merged_metadata: dict[str, Any] = dict(first.get("metadata", {}) or {})
    second_metadata = second.get("metadata", {}) or {}
    if "token_start" in merged_metadata and "token_start" in second_metadata:
        merged_metadata["token_start"] = min(
            int(merged_metadata["token_start"]), int(second_metadata["token_start"])
        )
    if "token_end" in merged_metadata and "token_end" in second_metadata:
        merged_metadata["token_end"] = max(
            int(merged_metadata["token_end"]), int(second_metadata["token_end"])
        )
    merged_ids = list(merged_metadata.get("merged_chunk_ids", []))
    for candidate in (first, second):
        chunk_id = candidate.get("id")
        if chunk_id is not None and chunk_id not in merged_ids:
            merged_ids.append(chunk_id)
    merged_metadata["merged_chunk_ids"] = merged_ids
    merged_metadata["overlap_words_merged"] = overlap_words

    return {
        **first,
        "id": f"{first.get('id', '')}+{second.get('id', '')}",
        "text": merged_text,
        "sources": _dedupe_sources(
            list(first.get("sources", [])) + list(second.get("sources", []))
        ),
        "score": max(
            float(first.get("score", 0.0)), float(second.get("score", 0.0))
        ),
        "metadata": merged_metadata,
    }


def merge_overlapping_results(
    results: Sequence[dict[str, Any]],
    min_overlap_words: int = settings.min_overlap_words,
) -> list[dict[str, Any]]:
    """Merge overlapping/adjacent chunks with >= min_overlap_words shared words.

    When the end of one chunk matches the start of another for at least
    ``min_overlap_words`` consecutive words, the chunks are merged into one
    text (overlap kept once) and their source lists are unioned.
    """
    if not results:
        return []
    if min_overlap_words < 1:
        raise ValueError("min_overlap_words must be >= 1")

    merged: list[dict[str, Any]] = [dict(result) for result in results]
    while len(merged) > 1:
        best_pair: tuple[int, int, int] | None = None
        best_overlap = 0
        for i, first in enumerate(merged):
            first_words = str(first.get("text", "")).split()
            if not first_words:
                continue
            for j, second in enumerate(merged):
                if i == j:
                    continue
                second_words = str(second.get("text", "")).split()
                if not second_words:
                    continue
                overlap = _word_overlap(first_words, second_words, min_overlap_words)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_pair = (i, j, overlap)

        if best_pair is None:
            break

        i, j, overlap = best_pair
        combined = _merge_two_results(merged[i], merged[j], overlap)
        merged = [
            item for idx, item in enumerate(merged) if idx not in (i, j)
        ]
        merged.append(combined)

    return sorted(
        merged, key=lambda item: float(item.get("score", 0.0)), reverse=True
    )


def post_process(
    results: Sequence[dict[str, Any]],
    similarity_threshold: float = settings.similarity_threshold,
    min_overlap_words: int = settings.min_overlap_words,
    apply_threshold: bool = True,
) -> list[dict[str, Any]]:
    """Run deduplication, thresholding, and overlap merging on results."""
    if not results:
        return []
    processed = deduplicate_results(results)
    if apply_threshold:
        processed = threshold_results(processed, similarity_threshold)
    return merge_overlapping_results(processed, min_overlap_words)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Post-process retrieval results (deduplicate, threshold, merge "
            "overlaps). Reads JSON results from a file or stdin, e.g. "
            "python -m src.retrieval.retriever '3D Glasses' --json | "
            "python -m src.retrieval.post_processor"
        )
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="-",
        help="Path to JSON file containing retrieval results, or '-' for stdin (default).",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=settings.similarity_threshold,
        help=(
            "Minimum similarity score for dense/hybrid results "
            f"(default: {settings.similarity_threshold})."
        ),
    )
    parser.add_argument(
        "--min-overlap-words",
        type=int,
        default=settings.min_overlap_words,
        help=f"Minimum shared words required to merge chunks (default: {settings.min_overlap_words}).",
    )
    parser.add_argument(
        "--no-threshold",
        action="store_true",
        help="Skip similarity threshold filtering.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print processed results as a JSON array.",
    )
    return parser.parse_args(argv)


def _load_results(input_path: str) -> list[dict[str, Any]]:
    if input_path == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(input_path).read_text(encoding="utf-8")
    if not raw.strip():
        raise ValueError("No JSON input provided")

    payload = json.loads(raw)
    if isinstance(payload, dict):
        for key in ("results", "chunks", "retrieved_chunks"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                payload = candidate
                break
        else:
            raise ValueError(
                "Expected a JSON array of results or an object with a 'results' list"
            )
    if not isinstance(payload, list):
        raise ValueError("Expected a JSON array of retrieval results")
    results = [item for item in payload if isinstance(item, dict)]
    if len(results) != len(payload):
        raise ValueError("All retrieval results must be JSON objects")
    return results


def _print_human_results(results: Sequence[dict[str, Any]]) -> None:
    print(f"Processed results: {len(results)}")
    for rank, result in enumerate(results, start=1):
        print(
            f"\n[{rank}] id={result.get('id')} "
            f"score={float(result.get('score', 0.0)):.4f} "
            f"mode={result.get('retrieval_mode')}"
        )
        text = " ".join(str(result.get("text", "")).split())
        if len(text) > 300:
            text = text[:297] + "..."
        print(f"    text: {text}")
        for source in result.get("sources", []) or []:
            if isinstance(source, dict):
                print(f"    source: {source.get('title')} <{source.get('url')}>")


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint: post-process JSON retrieval results."""
    args = _parse_args(argv)
    try:
        results = _load_results(args.input)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    try:
        processed = post_process(
            results,
            similarity_threshold=args.similarity_threshold,
            min_overlap_words=args.min_overlap_words,
            apply_threshold=not args.no_threshold,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    if args.json:
        print(json.dumps(processed, ensure_ascii=False, indent=2))
    else:
        _print_human_results(processed)


if __name__ == "__main__":
    main()
