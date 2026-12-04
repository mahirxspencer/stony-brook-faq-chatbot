"""The evaluation harness itself must be correct, or its numbers mean nothing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import SAMPLE_FAQS

import eval_retrieval
import faq_core


@pytest.fixture
def dataset(write_faqs) -> faq_core.FaqDataset:
    return faq_core.load_faqs(write_faqs(SAMPLE_FAQS))


@pytest.fixture
def eval_set() -> dict[str, list[dict[str, str]]]:
    return {
        "in_scope": [
            {"question": SAMPLE_FAQS[0]["prompt"], "expected": SAMPLE_FAQS[0]["prompt"]},
            {"question": SAMPLE_FAQS[1]["prompt"], "expected": SAMPLE_FAQS[1]["prompt"]},
        ],
        "out_of_scope": [{"question": "What time does the dining hall close on weekends?"}],
    }


def test_perfect_retrieval_scores_one(dataset, eval_set, fake_model) -> None:
    report = eval_retrieval.evaluate(dataset, eval_set, model=fake_model, thresholds=(0.4, 0.9))

    assert report.in_scope == 2
    assert report.out_of_scope == 1
    assert report.recall_at_1 == 1.0
    assert report.mrr == 1.0
    assert len(report.sweep) == 2


def test_thresholds_are_monotonic(dataset, eval_set, fake_model) -> None:
    report = eval_retrieval.evaluate(
        dataset, eval_set, model=fake_model, thresholds=(0.0, 0.5, 0.95)
    )
    answered = [row.answered_in_scope for row in report.sweep]
    assert answered == sorted(answered, reverse=True)
    assert report.sweep[0].answered_in_scope == 2
    assert all(0.0 <= row.decision_accuracy <= 1.0 for row in report.sweep)


def test_unknown_expected_answer_scores_zero(dataset, fake_model) -> None:
    report = eval_retrieval.evaluate(
        dataset,
        {"in_scope": [{"question": "How do I apply?", "expected": "Not in this corpus"}], "out_of_scope": []},
        model=fake_model,
        thresholds=(0.3,),
    )
    assert report.recall_at_1 == 0.0
    assert report.mrr == 0.0


def test_empty_in_scope_is_not_a_division_error(dataset, fake_model) -> None:
    report = eval_retrieval.evaluate(
        dataset, {"in_scope": [], "out_of_scope": []}, model=fake_model, thresholds=(0.4,)
    )
    assert report.recall_at_1 == 0.0
    assert report.mrr == 0.0
    assert report.sweep[0].decision_accuracy == 0.0


def test_report_formatting_marks_current_threshold(dataset, eval_set, fake_model) -> None:
    report = eval_retrieval.evaluate(
        dataset, eval_set, model=fake_model, thresholds=(faq_core.DEFAULT_THRESHOLD,)
    )
    text = eval_retrieval.format_report(report)

    assert "recall@1" in text
    assert "false_answers" in text
    assert "<- current" in text
    assert "Best decision accuracy" in text


def test_out_of_scope_accepts_plain_strings(dataset, fake_model) -> None:
    """The shipped eval_set.json lists out-of-scope questions as bare strings."""
    report = eval_retrieval.evaluate(
        dataset,
        {
            "in_scope": [{"question": SAMPLE_FAQS[0]["prompt"], "expected": SAMPLE_FAQS[0]["prompt"]}],
            "out_of_scope": ["What time does the dining hall close on weekends?"],
        },
        model=fake_model,
        thresholds=(0.4,),
    )

    assert report.out_of_scope == 1
    assert report.recall_at_1 == 1.0


def test_shipped_eval_set_runs_end_to_end(fake_model) -> None:
    """Guards the real file's shape, not just a hand-built dict."""
    dataset = faq_core.load_faqs(faq_core.DEFAULT_DATA_PATH)
    eval_set = eval_retrieval.load_eval_set(eval_retrieval.DEFAULT_EVAL_SET)

    report = eval_retrieval.evaluate(dataset, eval_set, model=fake_model, thresholds=(0.4,))

    assert report.in_scope == len(eval_set["in_scope"])
    assert report.out_of_scope == len(eval_set["out_of_scope"])


def test_compare_modes_covers_every_configuration(dataset, eval_set, fake_model) -> None:
    results = eval_retrieval.compare_modes(
        dataset, eval_set, model=fake_model, thresholds=(0.4,)
    )

    labels = [label for label, _ in results]
    assert labels == ["embedding", "embedding+acronyms", "hybrid+acronyms"]
    assert all(report.sweep for _, report in results)


def test_comparison_table_reports_each_mode(dataset, eval_set, fake_model) -> None:
    results = eval_retrieval.compare_modes(
        dataset, eval_set, model=fake_model, thresholds=(faq_core.DEFAULT_THRESHOLD,)
    )
    text = eval_retrieval.format_comparison(results)

    assert "recall@1" in text
    for label, _ in results:
        assert label in text


def test_hybrid_mode_is_accepted_and_measured(dataset, eval_set, fake_model) -> None:
    report = eval_retrieval.evaluate(
        dataset, eval_set, model=fake_model, thresholds=(0.4,), mode="hybrid"
    )
    assert report.in_scope == len(eval_set["in_scope"])
    assert 0.0 <= report.recall_at_1 <= 1.0


def test_load_eval_set_reads_both_sections(tmp_path: Path) -> None:
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"in_scope": [{"question": "q", "expected": "e"}]}), encoding="utf-8")

    eval_set = eval_retrieval.load_eval_set(path)

    assert eval_set["in_scope"][0]["question"] == "q"
    assert eval_set["out_of_scope"] == []


def test_shipped_eval_set_references_real_faqs() -> None:
    """The checked-in eval set must stay consistent with the shipped data."""
    dataset = faq_core.load_faqs(faq_core.DEFAULT_DATA_PATH)
    eval_set = eval_retrieval.load_eval_set(eval_retrieval.DEFAULT_EVAL_SET)

    known = {faq["prompt"] for faq in dataset.faqs}
    assert eval_set["in_scope"], "the shipped eval set is empty"
    for item in eval_set["in_scope"]:
        assert item["expected"] in known, f"eval item points at an unknown FAQ: {item['expected']}"
