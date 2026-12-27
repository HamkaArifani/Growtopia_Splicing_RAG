from __future__ import annotations

from pathlib import Path

import pytest

from src.guardrails.output_guard import FALLBACK_MESSAGE, strip_sources_section, validate_output
from src.pipeline import (
    RAGPipeline,
    filter_relevant_sources,
    format_answer_with_sources,
)

CANDIDATES = [
    {"title": "3D Glasses", "url": "https://growtopiawiki.com/w/3D_Glasses"},
    {"title": "Acid", "url": "https://growtopiawiki.com/w/Acid"},
    {
        "title": "Acid-Washed Skinny Jeans",
        "url": "https://growtopiawiki.com/w/Acid-Washed_Skinny_Jeans",
    },
    {
        "title": "Adventure Checkpoint",
        "url": "https://growtopiawiki.com/w/Adventure_Checkpoint",
    },
    {
        "title": "Adventure Item - Banana",
        "url": "https://growtopiawiki.com/w/Adventure_Item_-_Banana",
    },
    {"title": "Blue Block", "url": "https://growtopiawiki.com/w/Blue_Block"},
    {"title": "Cactus", "url": "https://growtopiawiki.com/w/Cactus"},
    {"title": "Plumbing", "url": "https://growtopiawiki.com/w/Plumbing"},
]


def test_filter_relevant_sources_selects_only_target_from_multi_item_chunk() -> None:
    sources = filter_relevant_sources(
        CANDIDATES,
        "How to splice Acid?",
        "To splice Acid, combine Cactus and Plumbing.",
    )

    assert [source["title"] for source in sources] == ["Acid"]


def test_filter_relevant_sources_prefers_longest_title_across_hyphens() -> None:
    sources = filter_relevant_sources(
        CANDIDATES,
        "How to make Acid-Washed Skinny Jeans?",
        "To splice Acid-Washed Skinny Jeans, combine Acid and Blue Block.",
    )

    assert [source["title"] for source in sources] == ["Acid-Washed Skinny Jeans"]


def test_filter_relevant_sources_matches_short_typo_query_to_official_name() -> None:
    sources = filter_relevant_sources(
        CANDIDATES,
        "how to make adventure banana?",
        "To splice Adventure Item - Banana, combine Wall Like An Egyptian and Prehistoric Palm.",
    )

    assert [source["title"] for source in sources] == ["Adventure Item - Banana"]


def test_filter_relevant_sources_returns_empty_for_fallback_answer() -> None:
    sources = filter_relevant_sources(
        CANDIDATES,
        "How to splice Acid?",
        FALLBACK_MESSAGE,
        is_fallback=True,
    )

    assert sources == []


def test_filter_relevant_sources_returns_empty_for_blocked_query() -> None:
    sources = filter_relevant_sources(
        CANDIDATES,
        "How to splice Acid?",
        "To splice Acid, combine Cactus and Plumbing.",
        query_blocked=True,
    )

    assert sources == []


def test_filter_relevant_sources_keeps_multiple_requested_targets() -> None:
    sources = filter_relevant_sources(
        CANDIDATES,
        "How do I make Acid and Blue Block?",
        (
            "To splice Acid, combine Cactus and Plumbing. "
            "To splice Blue Block, combine Glass Pane and Blueberry."
        ),
    )

    assert {source["title"] for source in sources} == {"Acid", "Blue Block"}


def test_filter_relevant_sources_deduplicates_preserving_candidate_order() -> None:
    duplicated = [
        {"title": "Blue Block", "url": "https://growtopiawiki.com/w/Blue_Block"},
        {"title": "Acid", "url": "https://growtopiawiki.com/w/Acid"},
        {"title": "Blue Block", "url": "https://growtopiawiki.com/w/Blue_Block"},
    ]
    sources = filter_relevant_sources(
        duplicated,
        "How do I make Acid and Blue Block?",
        "To splice Acid, combine Cactus and Plumbing. To splice Blue Block, combine Glass Pane and Blueberry.",
    )

    assert [source["title"] for source in sources] == ["Blue Block", "Acid"]


def test_output_guard_strips_model_generated_sources_section() -> None:
    raw = (
        "To splice Acid, combine Cactus and Plumbing.\n\n"
        "Sources:\n- [Acid](https://growtopiawiki.com/w/Acid)"
    )
    result = validate_output(raw, context=[{"text": "Acid is a splicable block."}])

    assert result.is_fallback is False
    assert result.answer == "To splice Acid, combine Cactus and Plumbing."
    assert "Sources:" not in result.answer
    assert "sources_section_stripped" in result.flags
    assert strip_sources_section(raw) == result.answer


def test_pipeline_filters_sources_without_pruning_retrieved_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = {
        "id": "chunk_1",
        "text": (
            "3D Glasses is a splicable face item. To splice 3D Glasses, combine "
            "Red Glass Block and Blue Glass Block. Acid is a splicable block. "
            "To splice Acid, combine Cactus and Plumbing."
        ),
        "sources": [
            {"title": "3D Glasses", "url": "https://growtopiawiki.com/w/3D_Glasses"},
            {"title": "Acid", "url": "https://growtopiawiki.com/w/Acid"},
            {"title": "Cactus", "url": "https://growtopiawiki.com/w/Cactus"},
        ],
        "score": 1.0,
        "score_type": "bm25",
        "retrieval_mode": "sparse",
    }

    class FakeRetriever:
        def retrieve(self, *args, **kwargs):
            return [dict(chunk)]

    class FakeLLMClient:
        def generate(self, prompt: str) -> str:
            return "To splice Acid, combine Cactus and Plumbing."

    pipeline = object.__new__(RAGPipeline)
    pipeline.index_dir = Path("/tmp/index")
    pipeline.retrieval_mode = "sparse"
    pipeline.hybrid_lambda = 0.5
    pipeline.top_k = 3
    pipeline.retriever = FakeRetriever()
    pipeline.llm_client = FakeLLMClient()

    result = pipeline.run("How to splice Acid?")

    assert [source["title"] for source in result["sources"]] == ["Acid"]
    assert result["answer"] == "To splice Acid, combine Cactus and Plumbing."
    assert "Sources:" not in result["answer"]
    assert result["answer_with_sources"].endswith(
        "Sources:\n- [Acid](https://growtopiawiki.com/w/Acid)"
    )
    assert len(result["retrieved_chunks"]) == 1
    assert len(result["retrieved_chunks"][0]["sources"]) == 3
    assert "3D Glasses is a splicable face item" in result["retrieved_chunks"][0]["text"]


def test_format_answer_with_sources_omits_links_for_empty_sources() -> None:
    assert format_answer_with_sources("To splice Acid, combine Cactus and Plumbing.", []) == (
        "To splice Acid, combine Cactus and Plumbing."
    )
