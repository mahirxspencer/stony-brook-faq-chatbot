"""End-to-end tests of app.py through Streamlit's own AppTest harness.

AppTest runs the real script in-process: no browser, no network, and the
embedding model is monkeypatched to the deterministic fake. This is the closest
thing to "clicking through the app" that stays hermetic in CI.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("streamlit")

import streamlit as st  # noqa: E402
from conftest import ROOT, SAMPLE_FAQS  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import faq_core  # noqa: E402

APP_PATH = ROOT / "app.py"
ON_TOPIC = SAMPLE_FAQS[0]["prompt"]
PARAPHRASE = "How do I submit my Stony Brook application?"
OFF_TOPIC = "What is the airspeed velocity of an unladen swallow?"


@pytest.fixture
def make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_model):
    """Return a factory that boots app.py against a temporary knowledge base."""

    def _make(
        entries: list[dict[str, Any]] | None = None,
        data_path: Path | None = None,
        *,
        rerank: bool = False,
    ) -> AppTest:
        data = data_path or tmp_path / "faqs.json"
        if data_path is None:
            data.write_text(json.dumps(entries or SAMPLE_FAQS), encoding="utf-8")
        monkeypatch.setenv("FAQ_DATA_PATH", str(data))
        # Hermetic by default: no test downloads a cross-encoder unless it opts in.
        monkeypatch.setenv("FAQ_RERANK", "on" if rerank else "off")
        # Keep the fake embedder's cache out of the real .embedding_cache.
        monkeypatch.setenv("FAQ_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.setattr(faq_core, "load_model", lambda *a, **k: fake_model)
        st.cache_data.clear()
        st.cache_resource.clear()

        app = AppTest.from_file(str(APP_PATH), default_timeout=60)
        app.run()
        return app

    return _make


def ask(app: AppTest, question: str) -> AppTest:
    app.chat_input[0].set_value(question)
    app.run()
    return app


def test_app_renders_without_errors(make_app) -> None:
    app = make_app()
    assert not app.exception
    assert app.title[0].value == "Stony Brook FAQ Chatbot"
    assert len(app.session_state["messages"]) == 1


# A genuine near-duplicate of ON_TOPIC: the related-question floor is a ratio of
# the answer threshold (0.6 x 0.60 = 0.36 at the default), so an unrelated
# runner-up is deliberately not shown as "related".
RELATED_FAQ = {
    "prompt": "Where do I submit the Stony Brook University application online?",
    "answer": "Applications are submitted through the graduate admissions portal.",
    "urls": ["https://www.stonybrook.edu/apply"],
    "source_url": "https://www.stonybrook.edu/apply",
}


def test_confident_question_returns_answer_and_sources(make_app) -> None:
    app = ask(make_app([SAMPLE_FAQS[0], RELATED_FAQ]), ON_TOPIC)
    messages = app.session_state["messages"]

    assert not app.exception
    assert len(messages) == 3
    assert messages[1] == {"role": "user", "content": ON_TOPIC}
    assert "online" in messages[2]["content"].lower()
    assert messages[2]["links"]
    assert messages[2]["alternatives"]
    rendered = " ".join(markdown.value for markdown in app.markdown)
    assert "Sources" in rendered
    assert "https://www.stonybrook.edu" in rendered


class _FlatReranker:
    """Keeps the embedding order, so behaviour is comparable to no reranker."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls = getattr(self, "calls", 0) + 1
        return [0.0 for _ in pairs]


def test_reranker_is_used_when_enabled(make_app, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(faq_core, "load_reranker", lambda *a, **k: _FlatReranker())

    app = ask(make_app(rerank=True), ON_TOPIC)
    captions = " ".join(caption.value for caption in app.caption)

    assert not app.exception
    assert "Reranking: cross-encoder" in captions
    assert "online" in app.session_state["messages"][2]["content"].lower()


def test_unavailable_reranker_degrades_to_embeddings(make_app, monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise OSError("could not reach huggingface.co")

    monkeypatch.setattr(faq_core, "load_reranker", unavailable)

    app = ask(make_app(rerank=True), ON_TOPIC)
    captions = " ".join(caption.value for caption in app.caption)

    assert not app.exception
    assert "Reranking unavailable" in captions
    assert "online" in app.session_state["messages"][2]["content"].lower()


def test_answer_shows_the_program_label(make_app) -> None:
    labelled = [{**SAMPLE_FAQS[0], "source_label": "Program A"}]

    app = ask(make_app(labelled), ON_TOPIC)
    rendered = " ".join(markdown.value for markdown in app.markdown)

    assert not app.exception
    assert "Program A" in rendered


def test_off_topic_question_abstains(make_app) -> None:
    app = ask(make_app(), OFF_TOPIC)
    message = app.session_state["messages"][2]

    assert message["content"] == faq_core.FALLBACK_TEXT
    assert message["links"] == []


def test_threshold_slider_forces_abstention(make_app) -> None:
    """The highest threshold admits an exact question match and nothing looser."""
    app = make_app()
    app.slider[0].set_value(faq_core.MAX_THRESHOLD)
    app.run()

    app = ask(app, PARAPHRASE)
    assert app.session_state["messages"][2]["links"] == []
    assert app.session_state["messages"][2]["content"] == faq_core.FALLBACK_TEXT


def test_related_questions_toggle(make_app) -> None:
    """Unticking is display only, so re-ticking can restore what is stored."""
    app = make_app([SAMPLE_FAQS[0], RELATED_FAQ])
    app.checkbox[0].set_value(False)
    app.run()

    app = ask(app, ON_TOPIC)

    assert not app.exception
    assert app.session_state["messages"][2]["alternatives"]
    assert len(app.expander) == 0


def test_related_questions_toggle_hides_answers_already_shown(make_app) -> None:
    """Unticking must reach the transcript, not just the next answer."""
    app = ask(make_app([SAMPLE_FAQS[0], RELATED_FAQ]), ON_TOPIC)
    assert len(app.expander) == 1

    app.checkbox[0].set_value(False)
    app.run()

    assert not app.exception
    assert len(app.expander) == 0
    # The answer itself stays; only the expander goes.
    assert "online" in app.session_state["messages"][2]["content"].lower()

    app.checkbox[0].set_value(True)
    app.run()

    assert len(app.expander) == 1


def test_session_state_stays_json_serializable(make_app) -> None:
    app = ask(make_app(), ON_TOPIC)
    json.dumps(app.session_state["messages"])  # must not raise


def test_untrusted_answer_text_is_escaped(make_app) -> None:
    hostile = [
        {
            "prompt": ON_TOPIC,
            "answer": "![tracker](http://evil.example/leak.png) <script>alert(1)</script>",
            "urls": ["https://www.stonybrook.edu/faq"],
        }
    ]
    app = ask(make_app(hostile), ON_TOPIC)
    rendered = " ".join(markdown.value for markdown in app.markdown)

    assert "<script>" not in rendered
    assert r"\<script\>" in rendered
    assert "![tracker]" not in rendered


def test_missing_data_file_shows_error_not_traceback(make_app, tmp_path: Path) -> None:
    app = make_app(data_path=tmp_path / "does-not-exist.json")

    assert not app.exception
    assert app.error
    assert "Could not find" in app.error[0].value


def test_permission_denied_shows_error_not_traceback(
    make_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("access is denied")

    monkeypatch.setattr(faq_core, "load_faqs", denied)
    app = make_app()

    assert not app.exception
    assert app.error
    assert "access is denied" in app.error[0].value


def test_model_failure_shows_guidance(
    make_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(*args: Any, **kwargs: Any) -> Any:
        raise OSError("could not reach huggingface.co")

    monkeypatch.setattr(faq_core, "load_model", offline)
    st.cache_data.clear()
    st.cache_resource.clear()

    monkeypatch.setenv("FAQ_DATA_PATH", str(tmp_path / "faqs.json"))
    (tmp_path / "faqs.json").write_text(json.dumps(SAMPLE_FAQS), encoding="utf-8")
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()

    assert not app.exception
    assert app.error
    assert "embedding model" in app.error[0].value
    assert "could not reach huggingface.co" in " ".join(c.value for c in app.caption)


def test_skipped_entries_are_surfaced(make_app) -> None:
    app = make_app(SAMPLE_FAQS + [{"prompt": "Question with no answer"}])
    captions = " ".join(caption.value for caption in app.caption)
    assert "skipped" in captions


def test_reload_button_clears_cached_data(make_app) -> None:
    app = make_app()
    assert [button.label for button in app.button][0] == "Reload FAQ data"
    app.button[0].click().run()
    assert not app.exception


def test_new_chat_button_resets_history(make_app) -> None:
    app = ask(make_app(), ON_TOPIC)
    assert len(app.session_state["messages"]) == 3

    new_chat = next(button for button in app.button if button.label == "Start a new chat")
    new_chat.click().run()

    assert len(app.session_state["messages"]) == 1


# --------------------------------------------------------------- corpus freshness


def test_sidebar_says_when_no_scrape_date_was_recorded(make_app) -> None:
    """Without a sidecar the date is the file's own, and the caption says so."""
    app = make_app()

    captions = " ".join(caption.value for caption in app.caption)

    assert "Corpus file dated" in captions
    assert "No scrape date is recorded" in captions
    assert "Corpus refreshed" not in captions


def test_freshness_uses_the_recorded_scrape_date_not_the_checkout(
    make_app, tmp_path: Path
) -> None:
    data = tmp_path / "faqs.json"
    data.write_text(json.dumps(SAMPLE_FAQS), encoding="utf-8")
    # What a container leaves behind: the file was just copied, so its mtime is
    # now, while the data itself is days old.
    faq_core.corpus_date_path(data).write_text("2026-12-04\n", encoding="utf-8")

    app = make_app(data_path=data)
    captions = " ".join(caption.value for caption in app.caption)

    assert "Corpus refreshed 2026-12-04" in captions


def test_an_old_corpus_is_flagged_as_stale(make_app, tmp_path: Path) -> None:
    data = tmp_path / "old.json"
    data.write_text(json.dumps(SAMPLE_FAQS), encoding="utf-8")
    ancient = datetime.fromtimestamp(time.time() - 400 * 86_400).date()
    faq_core.corpus_date_path(data).write_text(f"{ancient}\n", encoding="utf-8")

    app = make_app(data_path=data)
    captions = " ".join(caption.value for caption in app.caption)

    assert "Corpus refreshed" in captions
    assert "re-run `ingest.py` to refresh" in captions
