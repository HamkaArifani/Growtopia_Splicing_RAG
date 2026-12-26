#!/usr/bin/env python3
"""Live test for src/generation/llm_client.py against LM Studio from WSL.

Run from the project root:
    venv/bin/python scripts/test_llm_client_live.py

Checks that the configured OPENAI_BASE_URL/OPENAI_MODEL responds, strips any
<think> blocks, answers a grounded question from context, and returns the exact
fallback message for an unsupported item.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import settings  # noqa: E402
from src.generation.llm_client import LLMClient  # noqa: E402
from src.generation.prompt_maker import build_prompt  # noqa: E402
from src.guardrails.output_guard import (  # noqa: E402
    FALLBACK_MESSAGE,
    strip_think_tags,
    validate_output,
)

SAMPLE_CONTEXT = (
    "3D Glasses is a splicable face item. "
    "To splice 3D Glasses, combine Red Glass Block and Blue Glass Block."
)


def main() -> int:
    client = LLMClient(temperature=0.0)
    print(f"Endpoint: {client.base_url}")
    print(f"Model:    {client.model}")

    # 1. Grounded question that must be answered from context.
    grounded_prompt = build_prompt("How do I make 3D Glasses?", SAMPLE_CONTEXT)
    started = time.perf_counter()
    try:
        raw_grounded = client.generate(grounded_prompt)
    except Exception as exc:
        print(f"FAIL: LM Studio request failed: {exc}")
        return 1
    elapsed = time.perf_counter() - started
    print(f"\n[grounded] {elapsed:.2f}s")
    print(raw_grounded)

    if not raw_grounded.strip():
        print("FAIL: empty response")
        return 1
    if "<think" in raw_grounded.lower() or "</think" in raw_grounded.lower():
        print("FAIL: leftover <think> tag in response")
        return 1
    if FALLBACK_MESSAGE in raw_grounded:
        print("FAIL: grounded answer unexpectedly returned fallback")
        return 1
    if "Red Glass Block" not in raw_grounded or "Blue Glass Block" not in raw_grounded:
        print("FAIL: grounded answer missing expected ingredients")
        return 1
    if validate_output(raw_grounded, context=SAMPLE_CONTEXT).is_fallback:
        print("FAIL: output guard rejected the grounded answer")
        return 1

    # 2. Out-of-corpus item must produce the exact fallback message.
    missing_prompt = build_prompt(
        "How do I make Laser Cannon?", SAMPLE_CONTEXT
    )
    started = time.perf_counter()
    try:
        raw_missing = client.generate(missing_prompt)
    except Exception as exc:
        print(f"FAIL: LM Studio request failed on fallback test: {exc}")
        return 1
    elapsed = time.perf_counter() - started
    print(f"\n[missing item] {elapsed:.2f}s")
    print(raw_missing)

    if "<think" in raw_missing.lower():
        print("FAIL: leftover <think> tag in missing-item response")
        return 1
    guarded_missing = validate_output(raw_missing, context=SAMPLE_CONTEXT)
    if guarded_missing.answer != FALLBACK_MESSAGE:
        print("FAIL: missing-item response is not the exact fallback message")
        return 1

    print("\nPASS: LM Studio responds cleanly with no leftover <think> tags")
    print(f"Config model={settings.openai_model}, base_url={settings.openai_base_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
