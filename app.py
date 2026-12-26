from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import PROJECT_ROOT, settings
from src.pipeline import (
    RAGPipeline,
    discover_index_dirs,
    resolve_index_dir,
)


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


@st.cache_resource(show_spinner="Loading embedding model and index...")
def load_pipeline(index_dir: str) -> RAGPipeline:
    """Load the retriever, embedding model, and pipeline once per index."""
    pipeline = RAGPipeline(index_dir=index_dir)
    pipeline.warm_up()
    return pipeline


def _render_debug(result: dict[str, Any]) -> None:
    with st.expander("Inspect retrieved context, sources & latency"):
        st.markdown(f"**Latency:** {float(result.get('latency_ms', 0.0)):.2f} ms")
        st.markdown(f"**Expanded query:** `{result.get('expanded_query', '')}`")
        st.markdown("**Guardrail status**")
        st.code(
            json.dumps(
                result.get("guardrail_status", {}),
                ensure_ascii=False,
                indent=2,
            ),
            language="json",
        )

        sources = result.get("sources", []) or []
        st.markdown(f"**Sources ({len(sources)})**")
        if sources:
            st.markdown(
                "\n".join(
                    f"- [{source.get('title', '')}]({source.get('url', '')})"
                    for source in sources
                )
            )
        else:
            st.caption("No sources attached to this response.")

        chunks = result.get("retrieved_chunks", []) or []
        st.markdown(f"**Retrieved chunks ({len(chunks)})**")
        if not chunks:
            st.caption("No chunks retrieved.")
        for idx, chunk in enumerate(chunks, start=1):
            st.markdown(
                f"**{idx}. `{chunk.get('id', '')}`** — "
                f"score={float(chunk.get('score', 0.0)):.4f}, "
                f"mode={chunk.get('retrieval_mode', '')}, "
                f"type={chunk.get('score_type', '')}"
            )
            chunk_sources = chunk.get("sources", []) or []
            if chunk_sources:
                st.caption(
                    "Chunk sources: "
                    + ", ".join(
                        str(source.get("title", ""))
                        for source in chunk_sources
                        if isinstance(source, dict)
                    )
                )
            st.text(str(chunk.get("text", "")))


def main() -> None:
    """Streamlit chat UI entrypoint."""
    st.set_page_config(
        page_title=settings.ui_title,
        page_icon="🌱",
        layout="wide",
    )
    st.title(settings.ui_title)
    st.caption("Ask about Growtopia splicing recipes. Answers are grounded in the local index.")

    index_dirs = discover_index_dirs()
    if not index_dirs:
        st.error(
            "No complete index found. Run `python -m src.indexing.indexer` first."
        )
        st.stop()

    try:
        default_dir = resolve_index_dir(None)
    except FileNotFoundError:
        default_dir = index_dirs[0]
    if default_dir not in index_dirs:
        index_dirs.insert(0, default_dir)

    labels = [_display_path(path) for path in index_dirs]
    default_index = index_dirs.index(default_dir)

    with st.sidebar:
        st.header("Retrieval settings")
        selected_label = st.selectbox(
            "Index directory",
            options=labels,
            index=default_index,
            help="Select which persisted FAISS/BM25 index to query.",
        )
        selected_index_dir = index_dirs[labels.index(selected_label)]

        retrieval_mode = st.selectbox(
            "RETRIEVAL_MODE",
            options=["hybrid", "sparse", "dense"],
            index=["hybrid", "sparse", "dense"].index(
                settings.retrieval_mode
                if settings.retrieval_mode in {"hybrid", "sparse", "dense"}
                else "hybrid"
            ),
        )
        hybrid_lambda = st.slider(
            "HYBRID_LAMBDA (dense weight)",
            min_value=0.0,
            max_value=1.0,
            value=float(settings.hybrid_lambda),
            step=0.05,
            help="Used only in hybrid mode: lambda * dense + (1 - lambda) * sparse.",
        )
        top_k = st.number_input(
            "TOP_K",
            min_value=1,
            max_value=10,
            value=int(settings.top_k),
            step=1,
        )

        st.divider()
        if st.button("Clear chat"):
            st.session_state.pop("messages", None)
            st.rerun()

        st.caption(
            f"Model: `{settings.openai_model}`\n\n"
            f"Endpoint: `{settings.openai_base_url}`"
        )

    try:
        pipeline = load_pipeline(str(selected_index_dir))
    except Exception as exc:
        st.error(f"Failed to load pipeline: {exc}")
        st.stop()

    st.caption(
        f"Index: `{_display_path(pipeline.index_dir)}` | "
        f"Mode: `{retrieval_mode}` | λ: `{hybrid_lambda:.2f}` | Top-K: `{top_k}`"
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("result"):
                _render_debug(message["result"])

    prompt = st.chat_input("Ask a Growtopia splicing question...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                result = pipeline.run(
                    prompt,
                    retrieval_mode=retrieval_mode,
                    hybrid_lambda=hybrid_lambda,
                    top_k=int(top_k),
                )
            except Exception as exc:
                st.error(f"Pipeline error: {exc}")
                st.stop()
            st.markdown(result["answer_with_sources"])
            _render_debug(result)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer_with_sources"],
                "result": result,
            }
        )


if __name__ == "__main__":
    main()
