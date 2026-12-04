"""Embeddings, retrieval, caching and the answer/abstain decision."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import SAMPLE_FAQS, FakeEmbedder

import faq_core


@pytest.fixture
def corpus(write_faqs) -> faq_core.FaqDataset:
    return faq_core.load_faqs(write_faqs(SAMPLE_FAQS))


# ---------------------------------------------------------------------- embeddings


def test_embeddings_are_normalized_float32(corpus, fake_model) -> None:
    embeddings = faq_core.build_embeddings(corpus.prompts, model=fake_model, use_cache=False)
    assert embeddings.dtype == np.float32
    assert embeddings.shape[0] == len(corpus.faqs)
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)


def test_build_embeddings_rejects_empty_corpus(fake_model) -> None:
    with pytest.raises(faq_core.FAQEmptyError):
        faq_core.build_embeddings((), model=fake_model, use_cache=False)


def test_fingerprint_changes_with_corpus_and_model() -> None:
    base = faq_core.fingerprint(("a", "b"))
    assert base == faq_core.fingerprint(("a", "b"))
    assert base != faq_core.fingerprint(("a", "c"))
    assert base != faq_core.fingerprint(("a", "b"), model_name="other-model")


def test_disk_cache_is_reused_without_re_encoding(corpus, fake_model, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    faq_core.build_embeddings(
        corpus.prompts, model=fake_model, cache_dir=cache_dir, use_cache=True
    )
    calls_after_first = fake_model.calls

    faq_core.build_embeddings(
        corpus.prompts, model=fake_model, cache_dir=cache_dir, use_cache=True
    )
    assert fake_model.calls == calls_after_first
    assert list(cache_dir.glob("*.npz"))


def test_corrupt_cache_is_rebuilt(corpus, fake_model, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / f"{faq_core.fingerprint(corpus.prompts)}.npz").write_bytes(b"not an npz")

    embeddings = faq_core.build_embeddings(
        corpus.prompts, model=fake_model, cache_dir=cache_dir, use_cache=True
    )
    assert embeddings.shape[0] == len(corpus.faqs)


def test_cache_miss_when_corpus_grows(corpus, fake_model, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    faq_core.build_embeddings(
        corpus.prompts, model=fake_model, cache_dir=cache_dir, use_cache=True
    )
    before = fake_model.calls
    faq_core.build_embeddings(
        corpus.prompts + ("A brand new question?",),
        model=fake_model,
        cache_dir=cache_dir,
        use_cache=True,
    )
    assert fake_model.calls > before


# ----------------------------------------------------------------------- retrieval


def test_retrieve_ranks_exact_question_first(corpus, fake_model) -> None:
    embeddings = faq_core.build_embeddings(corpus.prompts, model=fake_model, use_cache=False)
    matches = faq_core.retrieve(
        corpus.faqs[0]["prompt"], corpus.faqs, embeddings, top_k=2, model=fake_model
    )

    assert len(matches) == 2
    assert matches[0].prompt == corpus.faqs[0]["prompt"]
    assert matches[0].score >= matches[1].score
    assert isinstance(matches[0].score, float)
    assert -1.0001 <= matches[0].score <= 1.0001


def test_retrieve_clamps_top_k_to_corpus(corpus, fake_model) -> None:
    embeddings = faq_core.build_embeddings(corpus.prompts, model=fake_model, use_cache=False)
    assert len(faq_core.retrieve("application", corpus.faqs, embeddings, top_k=99, model=fake_model)) == 2


@pytest.mark.parametrize("top_k", [0, -3])
def test_retrieve_non_positive_top_k_returns_nothing(corpus, fake_model, top_k: int) -> None:
    embeddings = faq_core.build_embeddings(corpus.prompts, model=fake_model, use_cache=False)
    assert faq_core.retrieve("application", corpus.faqs, embeddings, top_k=top_k, model=fake_model) == []


def test_retrieve_on_empty_corpus_returns_nothing(fake_model) -> None:
    embeddings = np.zeros((0, FakeEmbedder.dim), dtype=np.float32)
    assert faq_core.retrieve("anything", [], embeddings, model=fake_model) == []


def test_empty_question_scores_near_zero(corpus, fake_model) -> None:
    embeddings = faq_core.build_embeddings(corpus.prompts, model=fake_model, use_cache=False)
    matches = faq_core.retrieve("   ", corpus.faqs, embeddings, top_k=2, model=fake_model)
    assert all(abs(match.score) < 1e-6 for match in matches)


def test_retrieval_is_deterministic(corpus, fake_model) -> None:
    embeddings = faq_core.build_embeddings(corpus.prompts, model=fake_model, use_cache=False)
    first = faq_core.retrieve("graduate business", corpus.faqs, embeddings, model=fake_model)
    second = faq_core.retrieve("graduate business", corpus.faqs, embeddings, model=fake_model)
    assert [m.prompt for m in first] == [m.prompt for m in second]
    assert [m.score for m in first] == [m.score for m in second]


def test_matches_do_not_alias_the_corpus(corpus, fake_model) -> None:
    embeddings = faq_core.build_embeddings(corpus.prompts, model=fake_model, use_cache=False)
    matches = faq_core.retrieve(corpus.faqs[0]["prompt"], corpus.faqs, embeddings, model=fake_model)
    matches[0].faq["answer"] = "MUTATED"
    assert corpus.faqs[0]["answer"] != "MUTATED"


# -------------------------------------------------------------------------- answer


@pytest.fixture
def indexed(corpus, fake_model):
    embeddings = faq_core.build_embeddings(corpus.prompts, model=fake_model, use_cache=False)
    return corpus, embeddings


def test_confident_answer_returns_answer_and_links(indexed, fake_model) -> None:
    corpus, embeddings = indexed
    answer = faq_core.answer_question(
        corpus.faqs[0]["prompt"], corpus.faqs, embeddings, model=fake_model
    )

    assert answer.confident
    assert answer.text.startswith("All applications")
    assert answer.links
    assert all(link.startswith("https://") for link in answer.links)
    assert answer.matched is not None


def test_below_threshold_abstains_without_links(indexed, fake_model) -> None:
    corpus, embeddings = indexed
    answer = faq_core.answer_question(
        "What is the airspeed velocity of an unladen swallow?",
        corpus.faqs,
        embeddings,
        threshold=0.42,
        model=fake_model,
    )

    assert not answer.confident
    assert answer.text == faq_core.FALLBACK_TEXT
    assert answer.links == ()


def test_max_threshold_abstains_for_partial_matches(indexed, fake_model) -> None:
    """Only an (almost) exact match may clear the highest offered threshold."""
    corpus, embeddings = indexed
    answer = faq_core.answer_question(
        "application deadline for business",
        corpus.faqs,
        embeddings,
        threshold=faq_core.MAX_THRESHOLD,
        model=fake_model,
    )
    assert not answer.confident
    assert answer.text == faq_core.FALLBACK_TEXT


def test_alternatives_respect_the_related_floor(indexed, fake_model) -> None:
    corpus, embeddings = indexed
    question = "application deadline for business"
    answer = faq_core.answer_question(question, corpus.faqs, embeddings, model=fake_model)
    floor = faq_core.related_floor(faq_core.DEFAULT_THRESHOLD)
    assert all(match.score >= floor for match in answer.alternatives)


def test_alternatives_can_be_switched_off(indexed, fake_model) -> None:
    corpus, embeddings = indexed
    answer = faq_core.answer_question(
        corpus.faqs[0]["prompt"],
        corpus.faqs,
        embeddings,
        show_alternatives=False,
        model=fake_model,
    )
    assert answer.alternatives == ()
    assert answer.confident


def test_related_floor_tracks_threshold_but_never_collapses() -> None:
    assert faq_core.related_floor(0.0) == faq_core.MIN_RELATED_SCORE
    assert faq_core.related_floor(0.5) == pytest.approx(0.3)
    assert faq_core.related_floor(1.0) == pytest.approx(faq_core.MAX_THRESHOLD * faq_core.RELATED_SCORE_RATIO)


# ------------------------------------------------------------------ program labels


def test_embed_text_prefixes_the_program_label() -> None:
    assert faq_core.embed_text({"prompt": "When is the deadline?", "source_label": "Program A"}) == (
        "Program A: When is the deadline?"
    )


def test_embed_text_without_a_label_is_the_bare_question() -> None:
    assert faq_core.embed_text({"prompt": "When is the deadline?"}) == "When is the deadline?"
    assert faq_core.embed_text({"prompt": "When is the deadline?", "source_label": ""}) == (
        "When is the deadline?"
    )


def test_normalize_entry_keeps_the_label_and_drops_blanks() -> None:
    kept = faq_core.normalize_entry(
        {"prompt": "Q?", "answer": "A.", "source_label": " Program A "}
    )
    dropped = faq_core.normalize_entry({"prompt": "Q?", "answer": "A.", "source_label": "  "})

    assert kept is not None and kept["source_label"] == "Program A"
    assert dropped is not None and "source_label" not in dropped
