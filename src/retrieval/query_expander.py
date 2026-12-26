from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Sequence

# Template-based domain expansion terms (no LLM calls). Terms are appended only
# when the corresponding concept is not already present in the query.
_DOMAIN_EXPANSIONS: tuple[tuple[str, str], ...] = (
    ("splic", "splice"),
    ("recipe", "recipe"),
    ("combin", "combine"),
    ("ingredient", "ingredients"),
)


def _contains_concept(query_lower: str, stem: str) -> bool:
    """Return True if the query already contains a word with the given stem."""
    return re.search(rf"\b{re.escape(stem)}\w*", query_lower) is not None


def expand_query(query: str) -> str:
    """Expand a Growtopia splicing query with lightweight template terms.

    The original query text (including exact Growtopia item names, casing and
    punctuation) is preserved verbatim; missing domain terms are appended so
    sparse and dense retrieval can match verbalized recipe sentences. For
    example, ``"How do I make 3D Glasses?"`` becomes
    ``"How do I make 3D Glasses? splice recipe combine ingredients"``.
    """
    cleaned = " ".join(query.split())
    if not cleaned:
        return ""

    query_lower = cleaned.lower()
    additions = [
        term
        for stem, term in _DOMAIN_EXPANSIONS
        if not _contains_concept(query_lower, stem)
    ]
    if not additions:
        return cleaned
    return f"{cleaned} {' '.join(additions)}"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Expand a Growtopia splicing query with template-based domain terms "
            "(no LLM calls). Example: python -m src.retrieval.query_expander "
            '"How do I make 3D Glasses?"'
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
        "--json",
        action="store_true",
        help="Print the result as JSON instead of plain text.",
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


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint: expand a query and print the original/expanded forms."""
    args = _parse_args(argv)
    query = _resolve_query(args)
    if not query.strip():
        print(
            "error: no query provided (pass a query argument or pipe it via stdin)",
            file=sys.stderr,
        )
        raise SystemExit(2)
    expanded = expand_query(query)
    if args.json:
        print(
            json.dumps(
                {"query": " ".join(query.split()), "expanded": expanded},
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    print(f"Original: {' '.join(query.split())}")
    print(f"Expanded: {expanded}")


if __name__ == "__main__":
    main()
