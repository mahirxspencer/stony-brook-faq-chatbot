"""Streamlit view for the Stony Brook FAQ chatbot.

All retrieval logic lives in :mod:`faq_core`; this file only handles layout,
session state and error presentation.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import faq_core  # noqa: E402  (path fix-up must precede the import)

GREETING = (
    "Hello! Ask me a question about the Stony Brook FAQ pages in my knowledge base."
)

# Measured on eval_set.json: reranking the embedding's top candidates keeps
# recall@1 at 0.922 but cuts confident wrong answers on out-of-scope questions
# from 5/12 to 1/12, because the reranker's pick carries a lower cosine than the
# embedding's pick. It is on by default and degrades to embeddings if the
# cross-encoder cannot be loaded (set FAQ_RERANK=off to skip it entirely).
_RERANK_OFF = {"0", "off", "false", "no"}
RERANK_ENABLED = os.environ.get("FAQ_RERANK", "on").strip().casefold() not in _RERANK_OFF

_GREETING_MESSAGE: dict[str, Any] = {"role": "assistant", "content": GREETING}

# Scraped answers are untrusted: escape markdown so they cannot inject links,
# images (tracking pixels) or formatting into the page.
_MARKDOWN_SPECIALS = re.compile(r"([\\`*_{}\[\]()#+.!|<>~-])")


def escape_markdown(text: str) -> str:
    return _MARKDOWN_SPECIALS.sub(r"\\\1", text)


def display_label(url: str) -> str:
    """Short, readable citation label for a URL."""
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    if path:
        tail = path.rsplit("/", 1)[-1].replace(".php", "").replace("-", " ").replace("_", " ")
        if tail:
            return f"{parsed.netloc} — {tail}"
    return parsed.netloc or url


@st.cache_data(show_spinner=False)
def cached_dataset(path: str, modified_ns: int) -> faq_core.FaqDataset:
    """Load the FAQ file, re-reading it whenever the file changes on disk."""
    del modified_ns  # part of the cache key only
    return faq_core.load_faqs(path)


@st.cache_resource(show_spinner=False)
def cached_model() -> Any:
    return faq_core.load_model()


@st.cache_data(show_spinner=False)
def cached_embeddings(texts: tuple[str, ...]) -> Any:
    # cache_data hands each session its own copy, so no session can mutate the
    # array another session is reading.
    return faq_core.build_embeddings(texts, model=cached_model())


@st.cache_resource(show_spinner=False)
def cached_reranker() -> Any:
    """The cross-encoder, or ``None`` when it is unavailable.

    A reranker is an optional refinement: when its model cannot be downloaded
    the app still answers from embeddings rather than failing.
    """
    try:
        return faq_core.load_reranker()
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


@st.cache_resource(show_spinner=False)
def cached_lexical_index(prompts: tuple[str, ...]) -> faq_core.LexicalIndex:
    """BM25 index for hybrid retrieval (read-only, safe to share)."""
    return faq_core.build_lexical_index(prompts)


def initialize_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [dict(_GREETING_MESSAGE)]


def render_message(message: dict[str, Any], *, show_alternatives: bool = True) -> None:
    with st.chat_message(message["role"]):
        st.markdown(escape_markdown(str(message.get("content", ""))), unsafe_allow_html=False)

        links = message.get("links") or []
        if links:
            st.markdown("**Sources**")
            # The program label matters when several programs answer the same
            # question: it says whose deadline or policy this is.
            label = str(message.get("label") or "")
            prefix = f"{escape_markdown(label)} — " if label else ""
            for link in links:
                st.markdown(f"- {prefix}[{escape_markdown(display_label(link))}]({link})")

        alternatives = message.get("alternatives") or []
        # Checked at render time, not only when answering: an answer already on
        # screen has to respect the toggle too, or unticking it does nothing.
        if alternatives and show_alternatives:
            with st.expander("Related FAQ questions"):
                for alternative in alternatives:
                    score = float(alternative.get("score", 0.0))
                    label = str(alternative.get("label") or "")
                    suffix = f" — {escape_markdown(label)}" if label else ""
                    st.markdown(
                        f"- **{escape_markdown(str(alternative.get('prompt', '')))}**"
                        f"{suffix} ({score:.2f})"
                    )


def build_assistant_message(answer: faq_core.Answer) -> dict[str, Any]:
    """Session-state payload: prompts and scores only, never whole FAQ copies."""
    matched = answer.matched
    return {
        "role": "assistant",
        "content": answer.text,
        "label": str(matched.faq.get("source_label", "")) if matched is not None else "",
        "links": list(answer.links),
        "alternatives": [
            {
                "prompt": match.prompt,
                "score": round(match.score, 4),
                "label": match.faq.get("source_label", ""),
            }
            for match in answer.alternatives
        ],
    }


st.set_page_config(
    page_title="Stony Brook FAQ Chatbot",
    page_icon="🐺",
    layout="centered",
)

st.title("Stony Brook FAQ Chatbot")
st.caption(
    "Answers are retrieved from the scraped FAQ database using semantic similarity."
)

with st.sidebar:
    st.header("Settings")
    confidence_threshold = st.slider(
        "Minimum confidence",
        min_value=0.0,
        max_value=faq_core.MAX_THRESHOLD,
        value=faq_core.DEFAULT_THRESHOLD,
        step=0.01,
        help=(
            "Higher values make the chatbot more likely to say it could not "
            "find a reliable answer."
        ),
    )
    show_alternatives = st.checkbox("Show related questions", value=True)

    if st.button("Reload FAQ data"):
        st.cache_data.clear()
        st.rerun()

    if st.button("Start a new chat"):
        st.session_state.messages = [dict(_GREETING_MESSAGE)]
        st.rerun()

data_path = faq_core.default_data_path()

try:
    # Missing files are reported by load_faqs with a readable message; stat()
    # here only feeds the cache key so a changed file is picked up.
    modified_ns = data_path.stat().st_mtime_ns if data_path.exists() else 0
    dataset = cached_dataset(str(data_path), modified_ns)
    # Read from the path, not from the dataset: Streamlit keeps cache_data
    # across a hot reload, so a dataset pickled by the previous deploy can be
    # returned to newer code, and a field added to FaqDataset would then be
    # missing at runtime.
    refreshed = faq_core.corpus_date(data_path)
    recorded = faq_core.recorded_corpus_date(data_path) is not None
except (faq_core.FAQError, OSError) as error:
    st.error(str(error))
    st.stop()

with st.sidebar:
    st.divider()
    st.caption(f"Knowledge base: {dataset.summary()}")
    freshness, stale = faq_core.describe_freshness(refreshed, recorded=recorded)
    st.caption(f"{freshness} — re-run `ingest.py` to refresh." if stale else freshness)
    if not recorded:
        st.caption(
            "No scrape date is recorded for this file, so the date above is the file's own."
        )
    if dataset.skipped:
        st.caption(
            "Some entries had no question or no answer and were skipped. "
            "Re-run the scraper or check the JSON for empty fields."
        )

try:
    with st.spinner("Preparing the FAQ index…"):
        faq_embeddings = cached_embeddings(dataset.embed_texts)
        # Only built when hybrid retrieval is selected; the measured default is
        # embedding-only (see RETRIEVAL_MODE in faq_core).
        faq_lexical = (
            cached_lexical_index(dataset.prompts)
            if faq_core.RETRIEVAL_MODE == "hybrid"
            else None
        )
except (ImportError, OSError, RuntimeError, ValueError) as error:
    st.error(
        "Could not load the embedding model "
        f"(`{faq_core.MODEL_NAME}`). Check your network connection, or install it "
        "once with `python -c \"from sentence_transformers import SentenceTransformer; "
        "SentenceTransformer('all-MiniLM-L6-v2')\"` and re-run."
    )
    st.caption(f"Details: {type(error).__name__}: {error}")
    st.stop()

reranker = None
if RERANK_ENABLED:
    with st.spinner("Loading the reranker…"):
        reranker = cached_reranker()
    with st.sidebar:
        if reranker is None:
            st.caption(
                f"Reranking unavailable (`{faq_core.RERANK_MODEL}`); "
                "answers use embedding similarity only."
            )
        else:
            st.caption("Reranking: cross-encoder")

initialize_state()

for message in st.session_state.messages:
    render_message(message, show_alternatives=show_alternatives)

user_question = st.chat_input("Ask a Stony Brook question")

if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(escape_markdown(user_question), unsafe_allow_html=False)

    answer = faq_core.answer_question(
        user_question,
        dataset.faqs,
        faq_embeddings,
        threshold=confidence_threshold,
        top_k=faq_core.DEFAULT_TOP_K,
        # Computed either way: the checkbox is a display setting, so re-ticking
        # it brings related questions back for answers already on screen.
        show_alternatives=True,
        lexical=faq_lexical,
        lexical_mode=faq_core.RETRIEVAL_MODE,
        reranker=reranker,
    )

    assistant_message = build_assistant_message(answer)
    st.session_state.messages.append(assistant_message)
    render_message(assistant_message, show_alternatives=show_alternatives)
