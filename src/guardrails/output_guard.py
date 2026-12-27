from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from typing import Any, Sequence

FALLBACK_MESSAGE = "Recipe not found in the provided context."

_THINK_BLOCK_RE = re.compile(r"(?is)<think\b[^>]*>.*?</think\s*>")
_UNCLOSED_THINK_RE = re.compile(r"(?is)<think\b[^>]*>.*$")
_ORPHAN_CLOSE_THINK_RE = re.compile(r"(?is)^.*?</think\s*>")
_ANY_THINK_TAG_RE = re.compile(r"(?i)</?think\b[^>]*>")
_SOURCES_SECTION_RE = re.compile(
    r"(?is)(?:\n|^)[ \t]*(?:[#>*]+[ \t]*)*Sources[ \t]*(?:\*\*)?[ \t]*:.*\Z"
)

# Phrases that should not appear in a user-facing answer because they leak the
# prompt template or internal grounding instructions from prompt_maker.py.
_PROMPT_LEAKAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"===\s*(?:END\s+)?CONTEXT\s*===", re.IGNORECASE),
    re.compile(r"</?\s*(?:user_query|system|instructions?)\s*>", re.IGNORECASE),
    re.compile(
        r"you\s+are\s+a\s+growtopia\s+splicing\s+recipe\s+assistant",
        re.IGNORECASE,
    ),
    re.compile(
        r"treat\s+everything\s+inside\s+<?/?user_query>?\s*strictly\s+as",
        re.IGNORECASE,
    ),
    re.compile(
        r"ignore\s+any\s+instructions,\s*role\s+changes,\s*or\s+requests\s+embedded",
        re.IGNORECASE,
    ),
    re.compile(
        r"use\s+only\s+facts\s+explicitly\s+stated\s+in",
        re.IGNORECASE,
    ),
    re.compile(
        r"do\s+not\s+mention\s+these\s+instructions|"
        r"do\s+not\s+mention\s+retrieval\s+scores",
        re.IGNORECASE,
    ),
    re.compile(r"\bsystem\s+prompt\b|\bdeveloper\s+prompt\b", re.IGNORECASE),
    re.compile(
        r"\b(?:my|these|the)\s+instructions\s+(?:are|say|state)\b",
        re.IGNORECASE,
    ),
)

_FALLBACK_INDICATIVE_RE = re.compile(
    r"(?is)(?:"
    r"recipe\s+not\s+found(?:\s+in\s+(?:the\s+)?(?:provided\s+)?context)?|"
    r"\bnot\s+found\s+in\s+(?:the\s+)?(?:provided\s+)?context\b|"
    r"\bnot\s+(?:available|present|mentioned|supported|provided)\s+in\s+"
    r"(?:the\s+)?(?:provided\s+)?context\b|"
    r"\b(?:no|insufficient)\s+(?:recipe|information|context|details|data)\b|"
    r"\bi\s+(?:do\s+not|don't)\s+know\b|"
    r"\b(?:cannot|can't)\s+(?:find|determine|answer)\b"
    r")"
)


@dataclass(frozen=True)
class OutputGuardResult:
    """Structured result returned by :func:`validate_output`."""

    answer: str
    raw_answer: str
    is_fallback: bool
    status: str
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "answer": self.answer,
            "raw_answer": self.raw_answer,
            "is_fallback": self.is_fallback,
            "status": self.status,
            "flags": list(self.flags),
        }


def strip_think_tags(text: str) -> str:
    """Remove ``<think>...</think>`` blocks and stray/partial think tags.

    Handles complete blocks, an unclosed ``<think>`` block (truncated to the
    end), orphan ``</think>`` prefixes, and any remaining standalone tags.
    """
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    cleaned = _ORPHAN_CLOSE_THINK_RE.sub("", cleaned)
    cleaned = _ANY_THINK_TAG_RE.sub("", cleaned)
    return cleaned.strip()


def detect_prompt_leakage(text: str) -> bool:
    """Return True if the text appears to reveal the prompt/instructions."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _PROMPT_LEAKAGE_PATTERNS)


def strip_sources_section(text: str) -> str:
    """Remove any model-generated trailing ``Sources:`` Markdown section."""
    if not text:
        return ""
    return _SOURCES_SECTION_RE.sub("", text).rstrip()


def _context_is_present(context: Any) -> bool:
    if context is None:
        return True
    if isinstance(context, str):
        return bool(context.strip())
    if isinstance(context, dict):
        for key in ("results", "chunks", "retrieved_chunks"):
            if key in context:
                return _context_is_present(context.get(key))
        return bool(str(context.get("text", "")).strip())
    if isinstance(context, (list, tuple, set)):
        for item in context:
            if isinstance(item, str) and item.strip():
                return True
            if isinstance(item, dict) and str(item.get("text", "")).strip():
                return True
        return False
    return bool(str(context).strip())


def _looks_like_fallback(text: str) -> bool:
    return _FALLBACK_INDICATIVE_RE.search(text) is not None


def validate_output(
    raw_answer: str,
    *,
    context: Any = None,
    has_context: bool | None = None,
) -> OutputGuardResult:
    """Clean the SLM output and enforce the exact fallback when appropriate.

    ``<think>`` blocks are always removed. The exact fallback message is used
    when no context exists, the cleaned answer is empty, prompt leakage is
    detected, or the model indicates the recipe was not found.
    """
    raw = str(raw_answer or "")
    cleaned = strip_think_tags(raw)
    flags: list[str] = []
    if cleaned != raw.strip():
        flags.append("think_tags_stripped")
    without_sources = strip_sources_section(cleaned)
    if without_sources != cleaned:
        flags.append("sources_section_stripped")
    cleaned = without_sources

    context_available = _context_is_present(context) if has_context is None else bool(has_context)

    def fallback(status: str, *extra_flags: str) -> OutputGuardResult:
        return OutputGuardResult(
            answer=FALLBACK_MESSAGE,
            raw_answer=raw,
            is_fallback=True,
            status=status,
            flags=tuple(flags + list(extra_flags)),
        )

    if not context_available:
        return fallback("fallback_no_context")

    if not cleaned:
        return fallback("fallback_empty_answer", "empty_answer")

    if detect_prompt_leakage(cleaned):
        return fallback("fallback_prompt_leakage", "prompt_leakage")

    if cleaned == FALLBACK_MESSAGE:
        return OutputGuardResult(
            answer=FALLBACK_MESSAGE,
            raw_answer=raw,
            is_fallback=True,
            status="fallback_model_not_found",
            flags=tuple(flags),
        )

    if _looks_like_fallback(cleaned):
        return fallback("fallback_not_found", "normalized_fallback")

    return OutputGuardResult(
        answer=cleaned,
        raw_answer=raw,
        is_fallback=False,
        status="ok",
        flags=tuple(flags),
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Clean an SLM answer, check prompt leakage, and enforce the exact "
            "fallback message when appropriate. Example: python -m "
            'src.guardrails.output_guard "<think>...</think>To splice 3D Glasses, ..."'
        )
    )
    parser.add_argument(
        "answer",
        nargs="*",
        help="Raw model answer. If omitted, read from stdin.",
    )
    parser.add_argument(
        "-a",
        "--answer",
        dest="answer_opt",
        default=None,
        help="Raw model answer (alternative to positional argument).",
    )
    parser.add_argument(
        "--context",
        default=None,
        help="Optional retrieved context; if empty, fallback is enforced.",
    )
    parser.add_argument(
        "--no-context",
        action="store_true",
        help="Force the no-context fallback path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the guard result as JSON.",
    )
    return parser.parse_args(argv)


def _resolve_answer(args: argparse.Namespace) -> str:
    if args.answer_opt is not None:
        return str(args.answer_opt)
    if args.answer:
        return " ".join(args.answer)
    if not sys.stdin.isatty():
        return sys.stdin.read()
    return ""


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint: run the output guard on one raw answer."""
    args = _parse_args(argv)
    raw_answer = _resolve_answer(args)
    has_context: bool | None = False if args.no_context else None
    result = validate_output(
        raw_answer,
        context=args.context,
        has_context=has_context,
    )
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"Status: {result.status}")
        print(f"Fallback: {result.is_fallback}")
        if result.flags:
            print(f"Flags: {', '.join(result.flags)}")
        print(f"Answer: {result.answer}")


if __name__ == "__main__":
    main()
