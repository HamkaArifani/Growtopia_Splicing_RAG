from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.config import INDEXES_DIR, settings
from src.indexing.indexer import QUERY_PREFIX, tokenize

logger = logging.getLogger(__name__)


def min_max_normalize(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Min-max normalize scores to ``[0, 1]``; return zeros if constant."""
    scores = np.asarray(values, dtype=np.float64)
    if scores.size == 0:
        return scores
    v_min = float(np.min(scores))
    v_max = float(np.max(scores))
    if not np.isfinite(v_min) or not np.isfinite(v_max) or v_max == v_min:
        return np.zeros_like(scores)
    return (scores - v_min) / (v_max - v_min)


class Retriever:
    """Sparse (BM25), dense (FAISS/E5), and hybrid retriever.

    Loads the persisted artifacts produced by ``src.indexing.indexer`` once so
    callers (CLI, batch evaluation, Streamlit cache) can reuse the same object.
    """

    def __init__(
        self,
        index_dir: Path = INDEXES_DIR,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        chunk_path = self.index_dir / "chunks.json"
        meta_path = self.index_dir / "index_meta.json"
        faiss_path = self.index_dir / "faiss.index"
        bm25_path = self.index_dir / "bm25.pkl"

        for path in (chunk_path, meta_path, faiss_path, bm25_path):
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing index artifact {path}. Run `python -m src.indexing.indexer` first."
                )

        with chunk_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.chunks: list[dict[str, Any]] = (
            payload.get("chunks", payload) if isinstance(payload, dict) else payload
        )
        with meta_path.open("r", encoding="utf-8") as handle:
            self.meta: dict[str, Any] = json.load(handle)

        self.faiss_index = faiss.read_index(str(faiss_path))
        with bm25_path.open("rb") as handle:
            self.bm25: BM25Okapi = pickle.load(handle)

        self.embedding_model_name = str(
            model_name or self.meta.get("embedding_model") or settings.embedding_model
        )
        self.device = str(
            device or self.meta.get("embedding_device") or settings.device_embedding
        )
        self._embedding_model = None

    def _get_embedding_model(self):
        """Lazily load the SentenceTransformer model."""
        if self._embedding_model is None:
            from sentence_transformers import SentenceTransformer

            self._embedding_model = SentenceTransformer(
                self.embedding_model_name,
                device=self.device,
            )
        return self._embedding_model

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed a single query with the E5 ``"query: "`` prefix."""
        model = self._get_embedding_model()
        vector = model.encode(
            [f"{QUERY_PREFIX}{query}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32)

    def _default_top_k(self) -> int:
        """Use TOP_K=2 for semantic chunks and TOP_K=3 for fixed chunks."""
        chunking_method = ""
        if self.chunks:
            metadata = self.chunks[0].get("metadata", {})
            if isinstance(metadata, dict):
                chunking_method = str(metadata.get("chunking_method", "")).lower()
        if chunking_method == "semantic":
            return 2
        return settings.top_k or 3

    def _make_result(
        self,
        idx: int,
        score: float,
        retrieval_mode: str,
        score_type: str,
        **extra: Any,
    ) -> dict[str, Any]:
        chunk = self.chunks[idx]
        result: dict[str, Any] = {
            "id": chunk.get("id", f"chunk_{idx}"),
            "index": idx,
            "text": chunk.get("text", ""),
            "sources": chunk.get("sources", []),
            "metadata": chunk.get("metadata", {}),
            "score": float(score),
            "retrieval_mode": retrieval_mode,
            "score_type": score_type,
        }
        result.update(extra)
        return result

    def retrieve_sparse(
        self, query: str, top_k: int | None = None
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks with BM25 using shared query preprocessing."""
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks:
            return []

        k = min(top_k or self._default_top_k(), len(self.chunks))
        scores = np.asarray(self.bm25.get_scores(query_tokens), dtype=np.float64)
        order = np.argsort(-scores)[:k]
        return [
            self._make_result(
                int(idx),
                scores[idx],
                retrieval_mode="sparse",
                score_type="bm25",
            )
            for idx in order
        ]

    def retrieve_dense(
        self, query: str, top_k: int | None = None
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks by cosine similarity in the FAISS index."""
        if not query.strip() or not self.chunks:
            return []

        k = min(top_k or self._default_top_k(), self.faiss_index.ntotal)
        query_vector = self._embed_query(query)
        scores, indices = self.faiss_index.search(query_vector, k)

        results: list[dict[str, Any]] = []
        for idx, score in zip(indices[0], scores[0]):
            idx = int(idx)
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append(
                self._make_result(
                    idx,
                    float(score),
                    retrieval_mode="dense",
                    score_type="similarity",
                )
            )
        return results

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Retrieve with min-max normalized dense + sparse score fusion.

        ``score = lambda * dense_norm + (1 - lambda) * sparse_norm`` where
        ``lambda`` comes from ``HYBRID_LAMBDA`` unless overridden via ``lam``.
        """
        if not query.strip() or not self.chunks:
            return []

        lam = float(
            kwargs.pop("lam", kwargs.pop("lambda", settings.hybrid_lambda))
        )
        if not 0.0 <= lam <= 1.0:
            raise ValueError("lambda must be in [0, 1]")

        n_chunks = len(self.chunks)
        k = min(top_k or self._default_top_k(), n_chunks)

        # Dense scores aligned to chunk row order.
        query_vector = self._embed_query(query)
        dense_scores = np.zeros(n_chunks, dtype=np.float64)
        dense_k = min(self.faiss_index.ntotal, n_chunks)
        faiss_scores, faiss_indices = self.faiss_index.search(query_vector, dense_k)
        for idx, score in zip(faiss_indices[0], faiss_scores[0]):
            idx = int(idx)
            if 0 <= idx < n_chunks:
                dense_scores[idx] = float(score)

        # Sparse scores aligned to chunk row order.
        query_tokens = tokenize(query)
        if query_tokens:
            sparse_scores = np.asarray(
                self.bm25.get_scores(query_tokens), dtype=np.float64
            )
        else:
            sparse_scores = np.zeros(n_chunks, dtype=np.float64)

        dense_norm = min_max_normalize(dense_scores)
        sparse_norm = min_max_normalize(sparse_scores)
        combined = lam * dense_norm + (1.0 - lam) * sparse_norm

        order = np.argsort(-combined)[:k]
        return [
            self._make_result(
                int(idx),
                combined[idx],
                retrieval_mode="hybrid",
                score_type="similarity",
                dense_score=float(dense_scores[idx]),
                sparse_score=float(sparse_scores[idx]),
                dense_norm=float(dense_norm[idx]),
                sparse_norm=float(sparse_norm[idx]),
            )
            for idx in order
        ]

    def retrieve(
        self,
        query: str,
        mode: str | None = None,
        top_k: int | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Dispatch retrieval by mode: ``sparse``, ``dense`` or ``hybrid``."""
        resolved_mode = (mode or settings.retrieval_mode).strip().lower()
        if resolved_mode == "sparse":
            return self.retrieve_sparse(query, top_k=top_k)
        if resolved_mode == "dense":
            return self.retrieve_dense(query, top_k=top_k)
        if resolved_mode == "hybrid":
            return self.retrieve_hybrid(query, top_k=top_k, **kwargs)
        raise ValueError(
            f"Unsupported retrieval mode: {mode!r} (use 'sparse', 'dense', or 'hybrid')"
        )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Query the local FAISS (E5) and BM25 indexes using sparse, dense, "
            "or hybrid retrieval. Example: python -m src.retrieval.retriever "
            '"How do I make 3D Glasses?" --mode hybrid --top-k 3'
        )
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Query text. If omitted, the query is read from stdin.",
    )
    parser.add_argument(
        "-q",
        "--query",
        dest="query_opt",
        default=None,
        help="Query text (alternative to the positional argument).",
    )
    parser.add_argument(
        "--mode",
        choices=["sparse", "dense", "hybrid"],
        default=settings.retrieval_mode,
        help=f"Retrieval mode (default: {settings.retrieval_mode}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of chunks to retrieve (default: TOP_K or 2 for semantic chunks).",
    )
    parser.add_argument(
        "--lambda",
        dest="lam",
        type=float,
        default=settings.hybrid_lambda,
        help=f"Hybrid fusion weight for dense scores (default: {settings.hybrid_lambda}).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=INDEXES_DIR,
        help="Directory containing faiss.index, bm25.pkl, chunks.json and index_meta.json.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the embedding model (default from index metadata).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override the embedding device (default from index metadata).",
    )
    parser.add_argument(
        "--expand",
        action="store_true",
        help="Apply template-based query expansion before retrieval.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print retrieved results as a JSON array (pipeable to post_processor).",
    )
    return parser.parse_args(argv)


def _resolve_query(args: argparse.Namespace) -> str:
    if args.query_opt is not None:
        return str(args.query_opt)
    if args.query:
        return " ".join(args.query)
    if not sys.stdin.isatty():
        return sys.stdin.read()
    return ""


def _print_human_results(
    query: str,
    mode: str,
    results: Sequence[dict[str, Any]],
) -> None:
    print(f"Query: {query}")
    print(f"Mode:  {mode}")
    print(f"Results: {len(results)}")
    for rank, result in enumerate(results, start=1):
        print(
            f"\n[{rank}] id={result.get('id')} "
            f"score={float(result.get('score', 0.0)):.4f} "
            f"type={result.get('score_type')}"
        )
        text = " ".join(str(result.get("text", "")).split())
        if len(text) > 300:
            text = text[:297] + "..."
        print(f"    text: {text}")
        sources = result.get("sources", []) or []
        if sources:
            for source in sources:
                print(f"    source: {source.get('title')} <{source.get('url')}>")


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint: retrieve chunks from the saved local indexes."""
    args = _parse_args(argv)
    query = _resolve_query(args)
    if not query.strip():
        print(
            "error: no query provided (pass a query argument or pipe it via stdin)",
            file=sys.stderr,
        )
        raise SystemExit(2)

    try:
        retriever = Retriever(
            index_dir=args.index_dir,
            model_name=args.model,
            device=args.device,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    effective_query = query.strip()
    if args.expand:
        from src.retrieval.query_expander import expand_query

        effective_query = expand_query(effective_query)

    try:
        results = retriever.retrieve(
            effective_query,
            mode=args.mode,
            top_k=args.top_k,
            lam=args.lam,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        _print_human_results(effective_query, args.mode, results)


if __name__ == "__main__":
    main()
