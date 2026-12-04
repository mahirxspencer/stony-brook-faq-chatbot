"""Cross-encoder reranking: order, candidate window and confidence mapping.

The real cross-encoder is another network/hardware boundary, so these tests use
a scripted stand-in with the same ``predict(pairs) -> scores`` contract.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
from conftest import SAMPLE_FAQS

import faq_core


class ScriptedReranker:
    """Returns pre-set scores per FAQ prompt, like ``CrossEncoder.predict``."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.pairs_seen: list[list[tuple[str, str]]] = []

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self.pairs_seen.append(list(pairs))
        return [self.scores.get(prompt, 0.0) for _, prompt in pairs]


class ShortReranker:
    """Returns too few scores, which must not be silently accepted."""

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [0.0]


@pytest.fixture
def corpus(write_faqs) -> faq_core.FaqDataset:
    return faq_core.load_faqs(write_faqs(SAMPLE_FAQS))


@pytest.fixture
def embeddings(corpus, fake_model):
    return faq_core.build_embeddings(corpus.prompts, model=fake_model, use_cache=False)


def test_reranker_reorders_and_keeps_the_cosine_score() -> None:
    matches = [
        faq_core.Match(faq={"prompt": "first"}, score=0.9),
        faq_core.Match(faq={"prompt": "second"}, score=0.7),
    ]

    ordered = faq_core.rerank_matches("q", matches, ScriptedReranker({"first": -2.0, "second": 3.0}))

    assert [match.prompt for match in ordered] == ["second", "first"]
    assert [match.score for match in ordered] == [0.7, 0.9]
    assert [match.rerank_score for match in ordered] == [3.0, -2.0]


def test_retrieve_takes_the_final_order_from_the_reranker(corpus, embeddings, fake_model) -> None:
    question = SAMPLE_FAQS[0]["prompt"]
    baseline = faq_core.retrieve(question, corpus.faqs, embeddings, top_k=2, model=fake_model)
    assert baseline[0].prompt == question

    top, runner_up = baseline[0], baseline[1]
    reranker = ScriptedReranker({top.prompt: 0.0, runner_up.prompt: 5.0})
    reranked = faq_core.retrieve(
        question, corpus.faqs, embeddings, top_k=2, model=fake_model, reranker=reranker
    )

    assert reranked[0].prompt == runner_up.prompt
    # Cosine confidence is unchanged by reranking unless it is asked to rescore.
    assert reranked[0].score == pytest.approx(runner_up.score)


def test_sigmoid_confidence_maps_the_logit_onto_zero_to_one(corpus, embeddings, fake_model) -> None:
    question = SAMPLE_FAQS[0]["prompt"]
    reranker = ScriptedReranker({question: 2.5})

    matches = faq_core.retrieve(
        question,
        corpus.faqs,
        embeddings,
        top_k=1,
        model=fake_model,
        reranker=reranker,
        confidence="sigmoid",
    )

    assert matches[0].rerank_score == pytest.approx(2.5)
    assert matches[0].score == pytest.approx(1.0 / (1.0 + math.exp(-2.5)))
    assert 0.0 < matches[0].score < 1.0


def test_raw_confidence_keeps_the_reranker_score_as_is(corpus, embeddings, fake_model) -> None:
    question = SAMPLE_FAQS[0]["prompt"]
    reranker = ScriptedReranker({question: 0.83})

    matches = faq_core.retrieve(
        question,
        corpus.faqs,
        embeddings,
        top_k=1,
        model=fake_model,
        reranker=reranker,
        confidence="raw",
    )

    assert matches[0].score == pytest.approx(0.83)


def test_reranker_only_scores_the_candidate_window(corpus, embeddings, fake_model) -> None:
    reranker = ScriptedReranker({})

    faq_core.retrieve(
        "anything",
        corpus.faqs,
        embeddings,
        top_k=1,
        model=fake_model,
        reranker=reranker,
        candidates=1,
    )

    assert len(reranker.pairs_seen[0]) == 1


def test_rescoring_without_a_reranker_is_rejected(corpus, embeddings, fake_model) -> None:
    with pytest.raises(faq_core.FAQError):
        faq_core.retrieve("q", corpus.faqs, embeddings, model=fake_model, confidence="sigmoid")


def test_unknown_confidence_mode_is_rejected(corpus, embeddings, fake_model) -> None:
    with pytest.raises(ValueError):
        faq_core.retrieve("q", corpus.faqs, embeddings, model=fake_model, confidence="softmax")


def test_a_short_score_list_is_an_error() -> None:
    matches = [
        faq_core.Match(faq={"prompt": "a"}, score=0.5),
        faq_core.Match(faq={"prompt": "b"}, score=0.4),
    ]

    with pytest.raises(faq_core.FAQError):
        faq_core.rerank_matches("q", matches, ShortReranker())


def test_answer_question_reranks_before_deciding(corpus, embeddings, fake_model) -> None:
    question = SAMPLE_FAQS[0]["prompt"]
    reranker = ScriptedReranker({faq["prompt"]: 6.0 for faq in SAMPLE_FAQS})

    answer = faq_core.answer_question(
        question,
        corpus.faqs,
        embeddings,
        model=fake_model,
        reranker=reranker,
        confidence="sigmoid",
        threshold=0.99,
    )

    assert answer.confident
    assert answer.matched is not None
    assert answer.matched.score > 0.99


# --------------------------------------------------------------- program labels


def test_label_match_ignores_stopwords_and_short_tokens() -> None:
    assert faq_core.label_matches("What are the SPD deadlines?", "School of Professional Development (SPD)")
    assert not faq_core.label_matches("What is the deadline for the program?", "Program office services")
    assert not faq_core.label_matches("anything", "")


def test_the_named_program_wins_when_rerank_scores_tie() -> None:
    matches = [
        faq_core.Match(
            faq={"prompt": "When is the application deadline?",
                 "source_label": "Biochemistry and Cell Biology MS program"},
            score=0.80,
        ),
        faq_core.Match(
            faq={"prompt": "What are the deadlines for applying?",
                 "source_label": "School of Professional Development (SPD) admissions"},
            score=0.75,
        ),
    ]
    reranker = ScriptedReranker({"When is the application deadline?": 1.0,
                                 "What are the deadlines for applying?": 1.0})

    ordered = faq_core.rerank_matches("What are the SPD application deadlines?", matches, reranker)

    assert ordered[0].faq["source_label"].startswith("School of Professional")
    assert ordered[0].rerank_score == pytest.approx(1.0)  # raw logit, not boosted


def test_label_bonus_can_be_switched_off() -> None:
    matches = [
        faq_core.Match(faq={"prompt": "generic", "source_label": "Program A"}, score=0.80),
        faq_core.Match(faq={"prompt": "specific", "source_label": "Program B"}, score=0.75),
    ]
    reranker = ScriptedReranker({"generic": 1.0, "specific": 1.0})

    ordered = faq_core.rerank_matches("Program A deadline", matches, reranker, label_bonus=0.0)

    assert ordered[0].prompt == "generic"  # ties keep the incoming order
