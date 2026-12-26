from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import INDEXES_DIR, PROCESSED_DIR, settings

logger = logging.getLogger(__name__)

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "

# Conservative stopword list: removes only grammatical filler words so that
# Growtopia item names (including words like "block", "wall", "like", "item")
# remain searchable. Must be used identically at indexing and query time.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "and",
        "or",
        "by",
        "from",
        "as",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "i",
        "you",
        "we",
        "they",
        "he",
        "she",
        "my",
        "your",
        "our",
        "their",
        "what",
        "which",
        "who",
        "whom",
        "where",
        "when",
        "why",
        "how",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "have",
        "has",
        "had",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenize text for BM25 consistently at indexing and query time.

    Steps: lowercase, extract alphanumeric tokens (splitting punctuation and
    hyphens so "Acid-Washed" and "acid washed" match), then remove a small
    conservative set of English stopwords.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    return [token for token in tokens if token not in _STOPWORDS]


def load_chunks(chunks_path: Path = PROCESSED_DIR / "chunks.json") -> list[dict[str, Any]]:
    """Load chunk records from a chunker output JSON file."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    with chunks_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    raw_chunks = payload.get("chunks", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_chunks, list):
        raise ValueError(f"Unexpected chunks format in {chunks_path}")

    chunks: list[dict[str, Any]] = []
    for idx, chunk in enumerate(raw_chunks):
        if not isinstance(chunk, dict):
            continue
        text = str(chunk.get("text", "") or "").strip()
        if not text:
            logger.warning("Skipping chunk %d: empty text", idx)
            continue
        sources = chunk.get("sources", [])
        if not isinstance(sources, list):
            sources = []
        normalized = dict(chunk)
        normalized["text"] = text
        normalized["sources"] = [
            {
                "title": str(source.get("title", "")),
                "url": str(source.get("url", "")),
            }
            for source in sources
            if isinstance(source, dict)
        ]
        chunks.append(normalized)
    return chunks


def encode_passages(
    texts: Sequence[str],
    model_name: str | None = None,
    device: str | None = None,
    batch_size: int = 32,
) -> np.ndarray:
    """Embed passage texts with E5 ("passage: " prefix) as normalized vectors."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = SentenceTransformer(
        model_name or settings.embedding_model,
        device=device or settings.device_embedding,
    )
    prefixed = [f"{PASSAGE_PREFIX}{text}" for text in texts]
    embeddings = model.encode(
        prefixed,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Build an inner-product FAISS index over normalized embeddings."""
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D array")
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    # Inner product on L2-normalized vectors == cosine similarity.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def build_bm25_index(
    texts: Sequence[str],
) -> tuple[BM25Okapi, list[list[str]]]:
    """Build a BM25Okapi index using the shared tokenizer."""
    tokenized_corpus = [tokenize(text) for text in texts]
    if not any(tokenized_corpus):
        raise ValueError("Cannot build BM25 index: no tokens after preprocessing")
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, tokenized_corpus


def build_indexes(
    chunks: Sequence[dict[str, Any]],
    out_dir: Path = INDEXES_DIR,
    chunks_source: Path | None = None,
    model_name: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Build and persist FAISS + BM25 indexes and aligned chunk metadata.

    Files written to ``out_dir``:
    - ``faiss.index``: FAISS inner-product index of E5 passage embeddings.
    - ``bm25.pkl``: pickled ``BM25Okapi`` index.
    - ``chunks.json``: exact chunks aligned with index row positions, including
      each chunk's ``sources`` metadata.
    - ``index_meta.json``: index configuration and summary.
    """
    if not chunks:
        raise ValueError("No chunks available to index")

    texts = [str(chunk.get("text", "")) for chunk in chunks]
    resolved_model = model_name or settings.embedding_model
    resolved_device = device or settings.device_embedding

    logger.info(
        "Embedding %d chunks with %s on %s",
        len(texts),
        resolved_model,
        resolved_device,
    )
    embeddings = encode_passages(texts, model_name=resolved_model, device=resolved_device)
    faiss_index = build_faiss_index(embeddings)
    bm25, tokenized_corpus = build_bm25_index(texts)

    out_dir.mkdir(parents=True, exist_ok=True)
    faiss_path = out_dir / "faiss.index"
    bm25_path = out_dir / "bm25.pkl"
    indexed_chunks_path = out_dir / "chunks.json"
    meta_path = out_dir / "index_meta.json"

    faiss.write_index(faiss_index, str(faiss_path))
    with bm25_path.open("wb") as handle:
        pickle.dump(bm25, handle, protocol=pickle.HIGHEST_PROTOCOL)

    with indexed_chunks_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "chunk_count": len(chunks),
                "chunks": list(chunks),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    meta = {
        "chunk_count": len(chunks),
        "embedding_model": resolved_model,
        "embedding_device": resolved_device,
        "embedding_prefix": PASSAGE_PREFIX,
        "embedding_dim": int(faiss_index.d),
        "faiss_index": faiss_path.name,
        "bm25_index": bm25_path.name,
        "chunks_file": indexed_chunks_path.name,
        "chunks_source": str(chunks_source) if chunks_source else None,
        "bm25_avg_doc_len": float(bm25.avgdl),
        "bm25_tokenized_docs": len(tokenized_corpus),
    }
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)

    return {
        **meta,
        "out_dir": str(out_dir),
        "faiss_path": str(faiss_path),
        "bm25_path": str(bm25_path),
        "chunks_path": str(indexed_chunks_path),
        "meta_path": str(meta_path),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build FAISS (E5) and BM25 indexes from chunks.json."
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=PROCESSED_DIR / "chunks.json",
        help="Input chunks JSON path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=INDEXES_DIR,
        help="Output directory for FAISS, BM25, chunks and metadata files.",
    )
    parser.add_argument(
        "--model",
        default=settings.embedding_model,
        help="SentenceTransformer embedding model (default: intfloat/e5-small-v2).",
    )
    parser.add_argument(
        "--device",
        default=settings.device_embedding,
        help="Embedding device (default from env, e.g. cpu).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint: build and save FAISS + BM25 indexes."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args()
    chunks = load_chunks(args.chunks)
    summary = build_indexes(
        chunks,
        out_dir=args.out_dir,
        chunks_source=args.chunks,
        model_name=args.model,
        device=args.device,
    )
    print(
        f"Indexed {summary['chunk_count']} chunks "
        f"({summary['embedding_model']} on {summary['embedding_device']}, "
        f"dim={summary['embedding_dim']}) -> {summary['out_dir']}"
    )
    print(f"  FAISS: {summary['faiss_path']}")
    print(f"  BM25:  {summary['bm25_path']}")


if __name__ == "__main__":
    main()
