"""BM25, reciprocal-rank fusion, acronym expansion and hybrid ranking.

These cover the alternative retrieval path. The measured default is
embedding-only (see RETRIEVAL_MODE in faq_core), but the hybrid path ships and
is what `eval_retrieval.py --compare` exercises, so it is tested rather than
assumed to work.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from conftest import SAMPLE_FAQS

import faq_core

TICKET = "How do I appeal a parking ticket?"
TUITION = "What is the tuition rate for out of state students?"
MOTORCYCLE = "Do I need a permit to park a motorcycle?"
CONTRASTING_PROMPTS = [TICKET, TUITION, MOTORCYCLE]


class ScriptedEmbedder:
    """Embedder with hand-picked vectors, for testing the fusion math.

    ``retrieve`` embeds the query through this class, so a query mapped to
    ``[1, 0, 0]`` is most cosine-similar to ``TICKET`` and only second-most to
    ``MOTORCYCLE`` - the embeddings are confidently wrong, while BM25 knows the
    motorcycle question is the lexical match.
    """

    vectors: Mapping[str, list[float]] = {
        TICKET: [1.0, 0.0, 0.0],
        TUITION: [0.0, 0.0, 1.0],
        MOTORCYCLE: [0.8, 0.6, 0.0],
        # The query is embedded as if it were about tickets. BM25 sees
        # "motorcycle permit" (doc 2) and "rate" (doc 1), leaving doc 0 last.
        "motorcycle permit rate": [1.0, 0.0, 0.0],
    }

    def encode(self, texts: Any, **kwargs: Any) -> np.ndarray:
        rows = [np.array(self.vectors.get(str(t), [0.0, 0.0, 1.0]), dtype=np.float32) for t in texts]
        matrix = np.atleast_2d(np.array(rows, dtype=np.float32))
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms


# -------------------------------------------------------------------------- tokens


def test_tokenize_drops_stopwords_and_single_letters() -> None:
    assert faq_core.tokenize("How do I apply?") == ["apply"]
    assert faq_core.tokenize("FAFSA, TAP and EFC") == ["fafsa", "tap", "efc"]


def test_expand_query_appends_known_long_forms() -> None:
    expanded = faq_core.expand_query("SPD deadline")
    assert "school of professional development" in expanded
    assert expanded.startswith("SPD deadline")


def test_expand_query_leaves_plain_questions_alone() -> None:
    assert faq_core.expand_query("parking permit") == "parking permit"


def test_expand_query_deduplicates_repeated_acronyms() -> None:
    expanded = faq_core.expand_query("SFS refund and SFS billing")
    assert expanded.lower().count("student financial services") == 1


# ---------------------------------------------------------------------------- bm25


def test_bm25_ranks_the_lexical_match_first() -> None:
    index = faq_core.build_lexical_index(CONTRASTING_PROMPTS)
    scores = faq_core.bm25_scores(index, "parking ticket appeal")
    assert int(scores.argmax()) == 0


def test_bm25_unknown_terms_score_zero() -> None:
    index = faq_core.build_lexical_index(CONTRASTING_PROMPTS)
    assert faq_core.bm25_scores(index, "zebra xylophone").tolist() == [0.0, 0.0, 0.0]


def test_bm25_on_empty_corpus_is_safe() -> None:
    index = faq_core.build_lexical_index([])
    assert faq_core.bm25_scores(index, "anything").shape == (0,)


def test_idf_penalizes_common_terms() -> None:
    index = faq_core.build_lexical_index(["parking permit", "parking ticket", "tuition"])
    assert index.idf["parking"] < index.idf["tuition"]


# ---------------------------------------------------------------------------- fusion


def test_rrf_rewards_documents_both_rankers_like() -> None:
    # Doc 0 wins the embedding list, doc 1 wins the lexical one, doc 1 is second
    # in both -> it must come out on top.
    embedding = np.array([0.9, 0.8, 0.1], dtype=np.float32)
    lexical = np.array([0.1, 0.9, 0.5], dtype=np.float32)

    fused = faq_core._reciprocal_rank_fusion(embedding, lexical)

    assert fused.shape == (3,)
    assert int(fused.argmax()) == 1
    assert np.all(fused > 0)


# ---------------------------------------------------------------------------- hybrid


@pytest.fixture
def scripted_corpus() -> tuple[list[dict[str, Any]], np.ndarray, faq_core.LexicalIndex]:
    faqs = [
        {"prompt": prompt, "answer": "answer", "urls": [], "source_url": ""}
        for prompt in CONTRASTING_PROMPTS
    ]
    embedder = ScriptedEmbedder()
    embeddings = faq_core.build_embeddings(
        [faq["prompt"] for faq in faqs], model=embedder, use_cache=False
    )
    return faqs, embeddings, faq_core.build_lexical_index([faq["prompt"] for faq in faqs])


def test_embedding_only_trusts_the_wrong_winner(scripted_corpus) -> None:
    faqs, embeddings, _ = scripted_corpus
    matches = faq_core.retrieve(
        "motorcycle permit rate",
        faqs,
        embeddings,
        top_k=1,
        model=ScriptedEmbedder(),
        mode="embedding",
    )
    assert matches[0].prompt == TICKET


def test_hybrid_lets_the_lexical_consensus_win(scripted_corpus) -> None:
    faqs, embeddings, lexical = scripted_corpus
    matches = faq_core.retrieve(
        "motorcycle permit rate",
        faqs,
        embeddings,
        top_k=1,
        model=ScriptedEmbedder(),
        mode="hybrid",
        lexical=lexical,
    )
    assert matches[0].prompt == MOTORCYCLE


def test_hybrid_still_reports_true_cosine(write_faqs, fake_model) -> None:
    """Ranking may change, but the confidence score must stay comparable."""
    dataset = faq_core.load_faqs(write_faqs(SAMPLE_FAQS))
    embeddings = faq_core.build_embeddings(dataset.prompts, model=fake_model, use_cache=False)
    lexical = faq_core.build_lexical_index(dataset.prompts)
    question = dataset.faqs[0]["prompt"]

    matches = faq_core.retrieve(
        question, dataset.faqs, embeddings, top_k=2, model=fake_model, mode="hybrid", lexical=lexical
    )
    query = faq_core.encode_texts([question], model=fake_model)[0]

    for match in matches:
        index = next(i for i, faq in enumerate(dataset.faqs) if faq["prompt"] == match.prompt)
        assert match.score == pytest.approx(float(embeddings[index] @ query), abs=1e-6)


def test_hybrid_is_deterministic(write_faqs, fake_model) -> None:
    dataset = faq_core.load_faqs(write_faqs(SAMPLE_FAQS))
    embeddings = faq_core.build_embeddings(dataset.prompts, model=fake_model, use_cache=False)
    lexical = faq_core.build_lexical_index(dataset.prompts)

    first = faq_core.retrieve(
        "graduate business", dataset.faqs, embeddings, model=fake_model, mode="hybrid", lexical=lexical
    )
    second = faq_core.retrieve(
        "graduate business", dataset.faqs, embeddings, model=fake_model, mode="hybrid", lexical=lexical
    )
    assert [m.prompt for m in first] == [m.prompt for m in second]


def test_hybrid_builds_its_index_when_none_is_passed(write_faqs, fake_model) -> None:
    dataset = faq_core.load_faqs(write_faqs(SAMPLE_FAQS))
    embeddings = faq_core.build_embeddings(dataset.prompts, model=fake_model, use_cache=False)

    matches = faq_core.retrieve(
        dataset.faqs[1]["prompt"], dataset.faqs, embeddings, top_k=2, model=fake_model, mode="hybrid"
    )
    assert matches[0].prompt == dataset.faqs[1]["prompt"]


def test_unknown_mode_is_rejected(write_faqs, fake_model) -> None:
    dataset = faq_core.load_faqs(write_faqs(SAMPLE_FAQS))
    embeddings = faq_core.build_embeddings(dataset.prompts, model=fake_model, use_cache=False)

    with pytest.raises(ValueError, match="Unknown retrieval mode"):
        faq_core.retrieve("anything", dataset.faqs, embeddings, model=fake_model, mode="telepathy")


def test_answer_question_accepts_hybrid_arguments(write_faqs, fake_model) -> None:
    dataset = faq_core.load_faqs(write_faqs(SAMPLE_FAQS))
    embeddings = faq_core.build_embeddings(dataset.prompts, model=fake_model, use_cache=False)
    lexical = faq_core.build_lexical_index(dataset.prompts)

    answer = faq_core.answer_question(
        dataset.faqs[0]["prompt"],
        dataset.faqs,
        embeddings,
        model=fake_model,
        lexical=lexical,
        lexical_mode="hybrid",
        expand=True,
    )

    assert answer.confident
    assert answer.matched is not None
    assert answer.matched.prompt == dataset.faqs[0]["prompt"]
