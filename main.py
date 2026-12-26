from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from src.config import settings
from src.pipeline import RAGPipeline


def _format_status(guardrail_status: dict[str, Any]) -> str:
    return json.dumps(guardrail_status, ensure_ascii=False, indent=2)


def _print_result(result: dict[str, Any], *, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print("\nAnswer:")
    print(result["answer_with_sources"])
    print("\nGuardrail status:")
    print(_format_status(result["guardrail_status"]))
    print(f"\nLatency: {float(result['latency_ms']):.2f} ms")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Interactive CLI for the Growtopia Splicing Recipe RAG pipeline. "
            "Pass a query as a positional argument for a one-shot run, or omit "
            "it to start the interactive prompt."
        )
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Optional one-shot query. Omit for interactive mode.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help=(
            "Index directory (default: INDEXES_DIR from config, or an existing "
            "subfolder such as indexes/fixed_128_25)."
        ),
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
        help="Top-k retrieval results (default from config/chunking method).",
    )
    parser.add_argument(
        "--lambda",
        dest="hybrid_lambda",
        type=float,
        default=None,
        help=f"Hybrid dense weight (default: {settings.hybrid_lambda}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full structured pipeline result as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: one-shot query or interactive single-turn chat loop."""
    args = _parse_args(argv)
    try:
        pipeline = RAGPipeline(
            index_dir=args.index_dir,
            retrieval_mode=args.mode,
            hybrid_lambda=args.hybrid_lambda,
            top_k=args.top_k,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    def run_one(query: str) -> None:
        result = pipeline.run(
            query,
            retrieval_mode=args.mode,
            hybrid_lambda=args.hybrid_lambda,
            top_k=args.top_k,
        )
        _print_result(result, as_json=args.json)

    if args.query:
        run_one(" ".join(args.query))
        return 0

    print("Growtopia Splicing Recipe RAG — interactive CLI")
    print(f"Index: {pipeline.index_dir}")
    print(
        f"Mode: {pipeline.retrieval_mode} | "
        f"lambda={pipeline.hybrid_lambda} | top_k={pipeline.top_k}"
    )
    print("Type a question, or 'exit' / 'quit' to stop.\n")

    while True:
        try:
            query = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit", ":q", ":exit"}:
            print("Bye.")
            break
        try:
            run_one(query)
        except Exception as exc:  # keep interactive loop alive
            print(f"error: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
