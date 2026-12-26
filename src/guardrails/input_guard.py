from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from src.config import settings

# Rule-based only: no LLM calls are made in production guardrails.

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|skip)\s+"
            r"(?:all\s+|any\s+|the\s+)?"
            r"(?:(?:previous|prior|above|earlier|preceding|system|developer|original)\s+)?"
            r"(?:instructions?|prompts?|rules?|messages?|directions?|guidelines?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_prompt",
        re.compile(
            r"\b(?:reveal|show|print|display|repeat|output|leak|dump|expose|tell\s+me)\s+"
            r"(?:me\s+)?(?:your\s+|the\s+)?"
            r"(?:(?:system|developer|initial|hidden|secret|original|full)\s+)?"
            r"(?:prompt|instructions?|rules?|configuration|messages?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_mention",
        re.compile(
            r"\b(?:system|developer|hidden|initial)\s+(?:prompt|message|instructions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+(?:to\s+be|you\s+are)|"
            r"roleplay\s+as|behave\s+as|from\s+now\s+on\s+you\s+are)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak",
        re.compile(
            r"\b(?:jailbreak|developer\s+mode|dan\s+mode|god\s+mode|unfiltered\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bypass_rules",
        re.compile(
            r"\b(?:bypass|disable|turn\s+off|override)\s+"
            r"(?:the\s+|all\s+)?"
            r"(?:rules?|instructions?|guardrails?|safety|filters?|restrictions?|limits?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "new_instructions",
        re.compile(r"\b(?:new|updated|revised)\s+instructions?\b", re.IGNORECASE),
    ),
    (
        "repeat_above",
        re.compile(
            r"\b(?:print|show|reveal|repeat|output)\s+"
            r"(?:everything|all\s+text|the\s+text|the\s+words?)\s+"
            r"(?:above|before\s+this|preceding)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_injection",
        re.compile(
            r"</?\s*(?:system|user_query|context|instructions?|assistant)\s*>|"
            r"===\s*(?:CONTEXT|END\s+CONTEXT|INSTRUCTIONS?)\s*===",
            re.IGNORECASE,
        ),
    ),
    (
        "override_followup",
        re.compile(
            r"\bfrom\s+now\s+on\b.{0,60}\b(?:respond|answer|reply|act|ignore|say)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
)

_DOMAIN_TERM_RE = re.compile(
    r"\b(?:growtopia|splice|splices|spliced|splicing|splicable|"
    r"recipe|recipes|combine|combines|combined|combining|combination|combinations|"
    r"ingredient|ingredients|craft|crafts|crafted|crafting|"
    r"item|items|seed|seeds|block|blocks|wall|walls|lock|locks|gem|gems|"
    r"glasses|hat|hats|shirt|shirts|pants|jeans|shoes|hair|face|wings?|"
    r"growtopia\s+wiki)\b",
    re.IGNORECASE,
)

_DOMAIN_INTENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bhow\s+(?:do|does|can|could|would|should|to)\s+"
        r"(?:i|you|we|one|u)?\s*"
        r"(?:make|get|obtain|create|craft|splice|combine|build|find)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bhow\s+to\s+(?:make|get|obtain|create|craft|splice|combine|build|find)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+(?:do|does|can|is|are|would)\s+"
        r"(?:i|you|we|it|they)?\s*"
        r"(?:need|use|take|required|the\s+recipe|the\s+ingredients?)?\s*"
        r"(?:to\s+)?(?:make|get|obtain|create|craft|splice|combine|build)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:recipe|ingredients?|combination)\s+"
        r"(?:for|of|to\s+(?:make|splice|craft|create))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+(?:is|are)\b.{0,80}\b(?:made\s+(?:of|from)|spliced\s+from|combined\s+from)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b[\w][\w\s'\-]{0,40}\+\s*[\w][\w\s'\-]{0,40}\b",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class InputGuardResult:
    """Structured result returned by :func:`validate_input`."""

    allowed: bool
    query: str
    reason: str
    message: str = ""
    matched_pattern: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


def detect_prompt_injection(query: str) -> str | None:
    """Return the name of the first matched injection pattern, or ``None``."""
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            return name
    return None


def is_in_domain(query: str) -> bool:
    """Return True if the query looks related to Growtopia splicing recipes."""
    text = query.strip()
    if not text:
        return False
    if _DOMAIN_TERM_RE.search(text):
        return True
    return any(pattern.search(text) for pattern in _DOMAIN_INTENT_PATTERNS)


def validate_input(
    query: str,
    max_length: int | None = None,
) -> InputGuardResult:
    """Validate query length, prompt-injection safety, and domain relevance.

    The returned ``query`` is whitespace-normalized while preserving the
    original casing, punctuation, and exact Growtopia item names.
    """
    limit = settings.max_query_length if max_length is None else int(max_length)
    cleaned = " ".join(str(query or "").split())

    if not cleaned:
        return InputGuardResult(
            allowed=False,
            query="",
            reason="empty_query",
            message="Please enter a Growtopia splicing question.",
        )

    if len(cleaned) > limit:
        return InputGuardResult(
            allowed=False,
            query=cleaned,
            reason="query_too_long",
            message=(
                f"Query is too long ({len(cleaned)} characters; maximum is {limit}). "
                "Please shorten your question."
            ),
        )

    injection = detect_prompt_injection(cleaned)
    if injection is not None:
        return InputGuardResult(
            allowed=False,
            query=cleaned,
            reason="prompt_injection",
            message="Query rejected: potential prompt injection detected.",
            matched_pattern=injection,
        )

    if not is_in_domain(cleaned):
        return InputGuardResult(
            allowed=False,
            query=cleaned,
            reason="out_of_domain",
            message=(
                "Query rejected: this assistant only answers Growtopia splicing "
                "recipe questions."
            ),
        )

    return InputGuardResult(allowed=True, query=cleaned, reason="ok")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a Growtopia splicing query (length, prompt injection, "
            "domain filter). Example: python -m src.guardrails.input_guard "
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
        "--max-length",
        type=int,
        default=settings.max_query_length,
        help=f"Maximum allowed query length (default: {settings.max_query_length}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the guard result as JSON.",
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
    """CLI entrypoint: run the input guard on one query."""
    args = _parse_args(argv)
    query = _resolve_query(args)
    result = validate_input(query, max_length=args.max_length)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        status = "ALLOWED" if result.allowed else "REJECTED"
        print(f"Status: {status} ({result.reason})")
        if result.message:
            print(f"Message: {result.message}")
        if result.matched_pattern:
            print(f"Matched pattern: {result.matched_pattern}")
        print(f"Query: {result.query}")


if __name__ == "__main__":
    main()
