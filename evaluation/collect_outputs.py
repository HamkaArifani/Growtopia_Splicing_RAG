#!/usr/bin/env python3
"""Run the production RAG pipeline on the evaluation question set.

Collects clean answers (``result["answer"]`` without Markdown source links) and
retrieved contexts for one scenario or the full 3x3 chunking x retrieval matrix.

Examples:
    python evaluation/collect_outputs.py \
        --index-dir indexes/fixed_128_25 --mode hybrid

    python evaluation/collect_outputs.py --all-scenarios
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import RAGPipeline  # noqa: E402

DEFAULT_QUESTIONS_PATH = "data/eval/questions.json"
DEFAULT_OUT_DIR = "evaluation/results/outputs"
DEFAULT_TOP_K = 3
DEFAULT_HYBRID_LAMBDA = 0.35

SCENARIO_INDEXES = ("fixed_128_25", "fixed_256_100", "semantic")
SCENARIO_MODES = ("sparse", "dense", "hybrid")


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the current working directory or project root."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (ROOT / candidate).resolve()


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load evaluation questions from a JSON array."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("questions", payload.get("records", []))
    if not isinstance(payload, list):
        raise ValueError(f"Questions file must contain a JSON list: {path}")
    return payload


def scenario_slug(index_dir: Path, mode: str) -> str:
    """Return the canonical ``<index_name>__<mode>`` scenario identifier."""
    return f"{Path(index_dir).name}__{mode.strip().lower()}"


def extract_record(
    question: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Convert one pipeline result + question into the stored evaluation record."""
    guardrail_status = result.get("guardrail_status") or {}
    input_status = guardrail_status.get("input") or {}
    output_status = guardrail_status.get("output") or {}
    blocked = bool(guardrail_status.get("blocked", False))
    is_fallback = bool(output_status.get("is_fallback", False))

    if blocked:
        guardrail_reason = str(input_status.get("reason") or "blocked")
    else:
        guardrail_reason = str(output_status.get("status") or "ok")

    retrieved_chunks = result.get("retrieved_chunks") or []
    retrieved_contexts = [
        str(chunk.get("text", ""))
        for chunk in retrieved_chunks
        if isinstance(chunk, dict)
    ]

    return {
        "id": question.get("id"),
        "eval_group": question.get("eval_group"),
        "category": question.get("category"),
        "user_input": question.get("question"),
        "retrieved_contexts": retrieved_contexts,
        "response": str(result.get("answer", "")),
        "reference": question.get("reference"),
        "item_title": question.get("item_title"),
        "ingredients": list(question.get("ingredients") or []),
        "in_corpus": bool(question.get("in_corpus", False)),
        "forbidden_terms": list(question.get("forbidden_terms") or []),
        "latency_ms": float(result.get("latency_ms", 0.0)),
        "is_fallback": is_fallback,
        "guardrail_blocked": blocked,
        "guardrail_reason": guardrail_reason,
        "sources_count": len(result.get("sources") or []),
    }


def build_scenarios(args: argparse.Namespace) -> list[tuple[Path, str]]:
    """Resolve the list of ``(index_dir, retrieval_mode)`` scenarios to run."""
    if args.all_scenarios:
        scenarios: list[tuple[Path, str]] = []
        for index_name in SCENARIO_INDEXES:
            index_dir = resolve_path(Path("indexes") / index_name)
            for mode in SCENARIO_MODES:
                scenarios.append((index_dir, mode))
        return scenarios

    if args.index_dir is None:
        raise SystemExit(
            "error: provide --index-dir with --mode, or use --all-scenarios"
        )
    mode = (args.mode or "hybrid").strip().lower()
    return [(resolve_path(args.index_dir), mode)]


def collect_scenario(
    *,
    index_dir: Path,
    mode: str,
    questions: list[dict[str, Any]],
    top_k: int,
    hybrid_lambda: float,
    out_dir: Path,
    questions_path: Path,
) -> Path:
    """Run all questions for one scenario and write its JSON output file."""
    slug = scenario_slug(index_dir, mode)
    out_path = out_dir / f"{slug}.json"

    pipeline = RAGPipeline(
        index_dir=index_dir,
        retrieval_mode=mode,
        hybrid_lambda=hybrid_lambda,
        top_k=top_k,
    )

    records: list[dict[str, Any]] = []
    for idx, question in enumerate(questions, start=1):
        result = pipeline.run(
            str(question.get("question", "")),
            retrieval_mode=mode,
            hybrid_lambda=hybrid_lambda,
            top_k=top_k,
        )
        records.append(extract_record(question, result))
        print(
            f"[{slug}] {idx}/{len(questions)} {question.get('id', '?')} "
            f"({float(result.get('latency_ms', 0.0)):.1f} ms)",
            flush=True,
        )

    payload = {
        "scenario": slug,
        "index_name": index_dir.name,
        "index_dir": str(index_dir),
        "chunking": index_dir.name,
        "retrieval_mode": mode,
        "top_k": int(top_k),
        "hybrid_lambda": float(hybrid_lambda),
        "questions_file": str(questions_path),
        "question_count": len(records),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "records": records,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(records)} records to {out_path}")
    return out_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect clean pipeline outputs for every evaluation question. "
            "Run one scenario (--index-dir + --mode) or the full 3x3 matrix "
            "(--all-scenarios)."
        )
    )
    parser.add_argument(
        "--questions",
        default=DEFAULT_QUESTIONS_PATH,
        help=f"Path to the evaluation questions JSON (default: {DEFAULT_QUESTIONS_PATH}).",
    )
    parser.add_argument(
        "--index-dir",
        default=None,
        help="Index directory for a single scenario.",
    )
    parser.add_argument(
        "--mode",
        choices=list(SCENARIO_MODES),
        default="hybrid",
        help="Retrieval mode for a single scenario (default: hybrid).",
    )
    parser.add_argument(
        "--all-scenarios",
        action="store_true",
        help=(
            "Run the 3x3 matrix: fixed_128_25, fixed_256_100, semantic x "
            "sparse, dense, hybrid."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Top-k retrieval results (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--hybrid-lambda",
        type=float,
        default=DEFAULT_HYBRID_LAMBDA,
        help=f"Hybrid dense weight (default: {DEFAULT_HYBRID_LAMBDA}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on the number of questions (for quick smoke tests).",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for scenario JSON files (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip scenarios whose output JSON file already exists.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for collecting pipeline outputs."""
    args = _parse_args(argv)
    questions_path = resolve_path(args.questions)
    out_dir = resolve_path(args.out_dir)
    questions = load_questions(questions_path)
    if args.limit is not None:
        if args.limit <= 0:
            print("error: --limit must be a positive integer", file=sys.stderr)
            return 2
        questions = questions[: args.limit]

    try:
        scenarios = build_scenarios(args)
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return 2

    for index_dir, mode in scenarios:
        slug = scenario_slug(index_dir, mode)
        out_path = out_dir / f"{slug}.json"
        if args.skip_existing and out_path.exists():
            print(f"Skipping existing scenario: {out_path}")
            continue
        collect_scenario(
            index_dir=index_dir,
            mode=mode,
            questions=questions,
            top_k=args.top_k,
            hybrid_lambda=args.hybrid_lambda,
            out_dir=out_dir,
            questions_path=questions_path,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
