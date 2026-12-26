from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from openai import BadRequestError, OpenAI

from src.config import settings
from src.guardrails.output_guard import strip_think_tags


class LLMClient:
    """OpenAI-compatible client for the local SLM (e.g. Qwen3.5-4B in LM Studio)."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout: float = 120.0,
        disable_thinking: bool = True,
    ) -> None:
        self.base_url = str(base_url or settings.openai_base_url)
        self.api_key = str(api_key or settings.openai_api_key)
        self.model = str(model or settings.openai_model)
        self.temperature = float(temperature)
        self.max_tokens = (
            int(max_tokens) if max_tokens is not None else int(settings.llm_max_tokens)
        )
        self.timeout = float(timeout)
        self.disable_thinking = bool(disable_thinking)
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
        )

    def _create_completion(
        self,
        messages: list[dict[str, str]],
    ) -> Any:
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.disable_thinking:
            # Qwen3.x servers support disabling thinking via one of these
            # OpenAI-compatible extensions (LM Studio uses reasoning_effort;
            # llama.cpp/vLLM use chat_template_kwargs). Fall back to a plain
            # request when the server rejects the extra fields.
            try:
                return self.client.chat.completions.create(
                    **request_kwargs,
                    extra_body={
                        "reasoning_effort": "none",
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
            except BadRequestError:
                pass
        return self.client.chat.completions.create(**request_kwargs)

    def chat(self, messages: Sequence[dict[str, str]]) -> str:
        """Run a chat completion and return cleaned answer text."""
        response = self._create_completion([dict(message) for message in messages])
        if not getattr(response, "choices", None):
            return ""
        message = response.choices[0].message
        content = getattr(message, "content", "") or ""
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    parts.append(str(part.get("text", "")))
                else:
                    parts.append(str(getattr(part, "text", part)))
            content = "".join(parts)
        return strip_think_tags(str(content))

    def generate(self, prompt: str) -> str:
        """Generate an answer from a single raw prompt string."""
        return self.chat([{"role": "user", "content": prompt}])


def generate(prompt: str) -> str:
    """Convenience function: one generation call using configured settings."""
    return LLMClient().generate(prompt)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Send a prompt to the OpenAI-compatible local SLM endpoint. "
            "Example: python -m src.generation.llm_client "
            '"Say hello in one sentence."'
        )
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Prompt text. If omitted, read from stdin.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        dest="prompt_opt",
        default=None,
        help="Prompt text (alternative to positional argument).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Override model (default from config: {settings.openai_model}).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"Override base URL (default from config: {settings.openai_base_url}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print model metadata and answer as JSON.",
    )
    return parser.parse_args(argv)


def _resolve_prompt(args: argparse.Namespace) -> str:
    if args.prompt_opt is not None:
        return str(args.prompt_opt)
    if args.prompt:
        return " ".join(args.prompt)
    if not sys.stdin.isatty():
        return sys.stdin.read()
    return ""


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint: one SLM generation call."""
    args = _parse_args(argv)
    prompt = _resolve_prompt(args)
    if not prompt.strip():
        print(
            "error: no prompt provided (pass a prompt argument or pipe it via stdin)",
            file=sys.stderr,
        )
        raise SystemExit(2)

    client = LLMClient(
        base_url=args.base_url,
        model=args.model,
        temperature=0.0,
    )
    try:
        answer = client.generate(prompt)
    except Exception as exc:
        print(
            f"error: LLM request failed at {client.base_url} "
            f"(model={client.model}): {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    if args.json:
        print(
            json.dumps(
                {
                    "base_url": client.base_url,
                    "model": client.model,
                    "answer": answer,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(answer)


if __name__ == "__main__":
    main()
