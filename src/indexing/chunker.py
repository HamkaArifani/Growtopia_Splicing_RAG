from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from src.config import PROCESSED_DIR, settings

logger = logging.getLogger(__name__)

# Chunk sizes / overlaps used in the Agustiani et al. (2026) evaluation.
AGUSTIANI_FIXED_PRESETS: tuple[tuple[int, int], ...] = (
    (128, 25),
    (128, 50),
    (128, 100),
    (256, 25),
    (256, 50),
    (256, 100),
)
DEFAULT_BREAKPOINT_PERCENTILE = 95.0

_URL_TOKEN_RE = re.compile(r"\s*https?://\S+", flags=re.IGNORECASE)
_URL_ONLY_LINE_RE = re.compile(
    r"^\s*(?:(?:url|source|link)\s*[:\-]\s*)?https?://\S+\s*$",
    flags=re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def strip_url_lines(text: str) -> str:
    """Remove URL lines/tokens so URLs never enter the indexed chunk text.

    URLs belong to chunk ``sources`` metadata only. This is defensive: the
    verbalizer does not write URLs into ``.txt`` files, but if a URL line was
    added manually (e.g. ``URL: https://...``) it is removed here.
    """
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if _URL_ONLY_LINE_RE.match(line.strip()):
            continue
        without_urls = _URL_TOKEN_RE.sub("", line)
        cleaned_lines.append(without_urls.rstrip())
    return "\n".join(cleaned_lines).strip()


def load_verbalized_items(
    metadata_path: Path = PROCESSED_DIR / "verbalized_metadata.json",
) -> list[dict[str, str]]:
    """Load verbalized item records (``title``, ``url``, ``text``).

    The plain-text file referenced by each metadata entry is preferred when it
    exists (so manual edits to the processed text are respected); otherwise the
    inline ``text`` from the metadata JSON is used. URL lines are stripped from
    the returned text and only kept in the ``url`` field.
    """
    if not metadata_path.exists():
        raise FileNotFoundError(f"Verbalized metadata not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_items = payload.get("items", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        raise ValueError(f"Unexpected verbalized metadata format in {metadata_path}")

    base_dir = metadata_path.parent
    items: list[dict[str, str]] = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        title = str(raw.get("title", "")).strip()
        url = str(raw.get("url", "")).strip()
        text = str(raw.get("text", "") or "")

        txt_rel = raw.get("file")
        if txt_rel:
            txt_path = base_dir / str(txt_rel)
            if txt_path.exists():
                text = txt_path.read_text(encoding="utf-8")

        text = strip_url_lines(text)
        if not text:
            logger.warning("Skipping item %r: empty verbalized text", title or "<untitled>")
            continue

        items.append({"title": title, "url": url, "text": text})

    return items


def _source_for(item: dict[str, str]) -> dict[str, str]:
    """Build the canonical source metadata entry for one item."""
    return {"title": item["title"], "url": item["url"]}


def _dedupe_sources(sources: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Deduplicate sources by URL (falling back to title), preserving order."""
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, str]] = []
    for source in sources:
        key = (source.get("url", ""), source.get("title", ""))
        if key in seen:
            continue
        seen.add(key)
        unique.append({"title": source.get("title", ""), "url": source.get("url", "")})
    return unique


def chunk_fixed(
    items: Sequence[dict[str, str]],
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
    prefix: str | None = None,
) -> list[dict[str, Any]]:
    """Create fixed-size word-window chunks over all items.

    Args:
        items: Records with ``title``, ``url`` and ``text`` (no URLs in text).
        chunk_size: Maximum number of word tokens per chunk (Agustiani et al.
            use 128 and 256).
        chunk_overlap: Number of overlapping word tokens between chunks
            (Agustiani et al. use 25, 50 and 100).
        prefix: Optional chunk id prefix (defaults to ``fixed_<size>_<overlap>``).

    Returns:
        Chunk dicts with ``id``, ``text``, ``sources`` and ``metadata``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")

    words: list[str] = []
    word_sources: list[dict[str, str]] = []
    for item in items:
        source = _source_for(item)
        item_words = strip_url_lines(item["text"]).split()
        words.extend(item_words)
        word_sources.extend([source] * len(item_words))

    if not words:
        return []

    step = chunk_size - chunk_overlap
    id_prefix = prefix or f"fixed_{chunk_size}_{chunk_overlap}"
    chunks: list[dict[str, Any]] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        window_words = words[start:end]
        chunks.append(
            {
                "id": f"{id_prefix}_{len(chunks):04d}",
                "text": " ".join(window_words),
                "sources": _dedupe_sources(word_sources[start:end]),
                "metadata": {
                    "chunking_method": "fixed",
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "token_start": start,
                    "token_end": end,
                    "token_count": len(window_words),
                },
            }
        )
        if end >= len(words):
            break
        start += step

    return chunks


def _split_sentences(items: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    """Split item texts into sentence records that retain their source."""
    sentence_records: list[dict[str, Any]] = []
    for item in items:
        source = _source_for(item)
        normalized = re.sub(r"\s+", " ", strip_url_lines(item["text"])).strip()
        if not normalized:
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(normalized):
            sentence = sentence.strip()
            if sentence:
                sentence_records.append({"text": sentence, "source": source})
    return sentence_records


def _default_embedder(
    sentences: Sequence[str],
    model_name: str | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Embed sentences with the E5 model and normalized passage embeddings."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_name or settings.embedding_model,
        device=device or settings.device_embedding,
    )
    prefixed = [f"passage: {sentence}" for sentence in sentences]
    embeddings = model.encode(
        prefixed,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


def chunk_semantic(
    items: Sequence[dict[str, str]],
    model_name: str | None = None,
    device: str | None = None,
    breakpoint_percentile_threshold: float = DEFAULT_BREAKPOINT_PERCENTILE,
    embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
    prefix: str = "semantic",
) -> list[dict[str, Any]]:
    """Create semantic chunks by splitting at embedding similarity drops.

    Sentences are embedded with ``intfloat/e5-small-v2`` (CPU by default),
    adjacent cosine distances are computed, and a new chunk starts wherever the
    distance exceeds the configured percentile threshold (95 by default,
    following the semantic-splitter approach).
    """
    if not 0.0 <= breakpoint_percentile_threshold <= 100.0:
        raise ValueError("breakpoint_percentile_threshold must be in [0, 100]")

    sentence_records = _split_sentences(items)
    if not sentence_records:
        return []

    sentences = [record["text"] for record in sentence_records]
    if len(sentences) == 1:
        embeddings = None
        distances = np.empty((0,), dtype=np.float32)
    else:
        if embedder is None:
            embeddings = _default_embedder(sentences, model_name=model_name, device=device)
        else:
            embeddings = np.asarray(embedder(sentences), dtype=np.float32)
        if embeddings.shape[0] != len(sentences):
            raise ValueError("Embedder returned a different number of vectors than sentences")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0, 1.0, norms)
        embeddings = embeddings / safe_norms
        similarities = np.sum(embeddings[:-1] * embeddings[1:], axis=1)
        distances = 1.0 - similarities

    break_after: set[int] = set()
    if distances.size > 0:
        threshold = float(np.percentile(distances, breakpoint_percentile_threshold))
        # Strict comparison: if all distances are identical, keep one chunk
        # instead of splitting every sentence.
        if not np.allclose(distances, distances[0]):
            break_after = {
                idx for idx, distance in enumerate(distances) if float(distance) > threshold
            }
        logger.info(
            "Semantic chunking: %d sentences, threshold=%.4f, %d breakpoints",
            len(sentences),
            threshold,
            len(break_after),
        )

    chunks: list[dict[str, Any]] = []
    group_start = 0
    for idx in range(len(sentences)):
        is_last = idx == len(sentences) - 1
        if idx not in break_after and not is_last:
            continue
        group_end = idx + 1
        group = sentence_records[group_start:group_end]
        chunks.append(
            {
                "id": f"{prefix}_{len(chunks):04d}",
                "text": " ".join(record["text"] for record in group),
                "sources": _dedupe_sources(record["source"] for record in group),
                "metadata": {
                    "chunking_method": "semantic",
                    "breakpoint_percentile_threshold": breakpoint_percentile_threshold,
                    "sentence_start": group_start,
                    "sentence_end": group_end,
                    "sentence_count": group_end - group_start,
                    "token_count": len(" ".join(r["text"] for r in group).split()),
                },
            }
        )
        group_start = group_end

    return chunks


def chunk_items(
    items: Sequence[dict[str, str]],
    mode: str = settings.chunking_mode,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
    **semantic_kwargs: Any,
) -> list[dict[str, Any]]:
    """Dispatch to fixed-size or semantic chunking."""
    normalized_mode = mode.strip().lower()
    if normalized_mode == "fixed":
        return chunk_fixed(items, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if normalized_mode == "semantic":
        return chunk_semantic(items, **semantic_kwargs)
    raise ValueError(f"Unsupported chunking mode: {mode!r} (use 'fixed' or 'semantic')")


def write_chunks_json(
    chunks: Sequence[dict[str, Any]],
    output_path: Path = PROCESSED_DIR / "chunks.json",
    chunking_method: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> Path:
    """Serialize chunks (with ``sources`` metadata) to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "chunk_count": len(chunks),
        "chunks": list(chunks),
    }
    if chunking_method is not None:
        payload["chunking_method"] = chunking_method
    if chunk_size is not None:
        payload["chunk_size"] = chunk_size
    if chunk_overlap is not None:
        payload["chunk_overlap"] = chunk_overlap
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chunk verbalized Growtopia items (fixed-size or semantic)."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=PROCESSED_DIR / "verbalized_metadata.json",
        help="Verbalized metadata JSON path.",
    )
    parser.add_argument(
        "--mode",
        choices=("fixed", "semantic", "all"),
        default=settings.chunking_mode,
        help="Chunking method, or 'all' to export every Agustiani preset.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=settings.chunk_size,
        help="Fixed chunk size in word tokens (default from env, e.g. 128/256).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=settings.chunk_overlap,
        help="Fixed chunk overlap in word tokens (default from env, e.g. 25/50/100).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROCESSED_DIR / "chunks.json",
        help="Output JSON path for fixed/semantic modes.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Output directory for scenario files when --mode all is used.",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=DEFAULT_BREAKPOINT_PERCENTILE,
        help="Semantic breakpoint percentile threshold (default: 95).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint: chunk verbalized items and write chunk JSON."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args()
    items = load_verbalized_items(args.metadata)

    if args.mode == "all":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for size, overlap in AGUSTIANI_FIXED_PRESETS:
            chunks = chunk_fixed(items, chunk_size=size, chunk_overlap=overlap)
            target = args.out_dir / f"chunks_fixed_{size}_{overlap}.json"
            write_chunks_json(
                chunks,
                target,
                chunking_method="fixed",
                chunk_size=size,
                chunk_overlap=overlap,
            )
            print(f"fixed ({size}/{overlap}): {len(chunks)} chunks -> {target}")

        semantic_chunks = chunk_semantic(
            items, breakpoint_percentile_threshold=args.percentile
        )
        semantic_target = args.out_dir / "chunks_semantic.json"
        write_chunks_json(
            semantic_chunks, semantic_target, chunking_method="semantic"
        )
        print(f"semantic: {len(semantic_chunks)} chunks -> {semantic_target}")
        return

    if args.mode == "fixed":
        chunks = chunk_fixed(
            items, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
        )
        write_chunks_json(
            chunks,
            args.out,
            chunking_method="fixed",
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    else:
        chunks = chunk_semantic(
            items, breakpoint_percentile_threshold=args.percentile
        )
        write_chunks_json(chunks, args.out, chunking_method="semantic")

    print(f"{args.mode}: {len(chunks)} chunks -> {args.out}")


if __name__ == "__main__":
    main()
