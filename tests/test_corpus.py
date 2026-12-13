"""Invariants of the shipped artefacts: the corpus, its source list, the eval set.

These run offline and need no model. They exist because two mechanisms carry
most of the retrieval quality — hand-written program labels and a curated
source list — and both fail silently: a page that quietly 404s just shrinks the
corpus, and a re-ingest without labels quietly breaks disambiguation between
programs that ask the same question.
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import ROOT

import faq_core
import ingest

DATA_PATH = ROOT / "stony_brook_faqs.json"
SOURCES_PATH = ROOT / "sources.txt"
EVAL_PATH = ROOT / "eval_set.json"


@pytest.fixture(scope="module")
def dataset() -> faq_core.FaqDataset:
    return faq_core.load_faqs(DATA_PATH)


@pytest.fixture(scope="module")
def eval_set() -> dict[str, list[dict[str, str]]]:
    return json.loads(EVAL_PATH.read_text(encoding="utf-8"))


def test_the_shipped_corpus_loads_without_skipped_entries(dataset) -> None:
    assert dataset.faqs
    assert dataset.skipped == 0, "a shipped corpus should not contain unusable entries"


def test_every_entry_carries_a_program_label(dataset) -> None:
    unlabelled = [faq["prompt"] for faq in dataset.faqs if not faq.get("source_label")]
    assert not unlabelled, (
        f"{len(unlabelled)} entries lost their label, e.g. {unlabelled[:3]}. "
        "Re-ingest with --from-file sources.txt."
    )


def test_every_listed_source_contributed_entries(dataset) -> None:
    listed = {faq_core.normalize_url(url) for url, _ in ingest.read_sources(SOURCES_PATH)}
    present = {faq_core.normalize_url(faq["source_url"]) for faq in dataset.faqs}

    missing = sorted(url for url in listed - present if url is not None)
    assert not missing, (
        f"{len(missing)} page(s) in sources.txt produced no entries "
        f"(dead page or broken extractor?): {missing[:3]}"
    )


def test_every_source_line_has_a_label() -> None:
    unlabelled = [url for url, label in ingest.read_sources(SOURCES_PATH) if not label]
    assert not unlabelled, f"sources.txt lines without a label: {unlabelled[:3]}"


def test_no_duplicate_prompts(dataset) -> None:
    prompts = [faq["prompt"].casefold() for faq in dataset.faqs]
    duplicates = {prompt for prompt in prompts if prompts.count(prompt) > 1}
    assert not duplicates, f"duplicate prompts: {sorted(duplicates)[:3]}"


def test_no_entry_has_an_empty_answer(dataset) -> None:
    assert all(faq["answer"].strip() for faq in dataset.faqs)


def test_each_expected_answer_resolves_to_exactly_one_prompt(dataset, eval_set) -> None:
    """An ambiguous needle would make the eval measure the wrong thing."""
    prompts = [faq["prompt"].casefold() for faq in dataset.faqs]
    ambiguous: list[str] = []
    for item in eval_set["in_scope"]:
        expected = item["expected"].casefold()
        matches = [prompt for prompt in prompts if expected in prompt]
        if len(matches) != 1:
            ambiguous.append(f"{item['expected']!r} -> {len(matches)} matches")

    assert not ambiguous, ambiguous[:3]


def test_eval_set_has_unique_questions(eval_set) -> None:
    questions = [item["question"].casefold() for item in eval_set["in_scope"]]
    questions += [question.casefold() for question in eval_set["out_of_scope"]]

    duplicates = {question for question in questions if questions.count(question) > 1}
    assert not duplicates, f"duplicate eval questions: {sorted(duplicates)[:3]}"


def test_eval_set_covers_in_and_out_of_scope(eval_set) -> None:
    assert len(eval_set["in_scope"]) >= 20
    assert len(eval_set["out_of_scope"]) >= 5


# ------------------------------------------------------------------- freshness


def test_freshness_reads_today_for_a_same_day_corpus() -> None:
    from datetime import datetime

    text, stale = faq_core.describe_freshness(
        datetime(2026, 12, 4, 9, 0), now=datetime(2026, 12, 4, 18, 30)
    )

    assert text == "Corpus refreshed 2026-12-04 (today)"
    assert stale is False


def test_freshness_counts_days_and_flags_staleness() -> None:
    from datetime import datetime

    recent, not_stale = faq_core.describe_freshness(
        datetime(2026, 12, 1), now=datetime(2026, 12, 4)
    )
    old, stale = faq_core.describe_freshness(datetime(2026, 1, 1), now=datetime(2026, 12, 4))

    assert recent == "Corpus refreshed 2026-12-01 (3 days ago)"
    assert not_stale is False
    assert stale is True
    assert "2026-01-01" in old


def test_freshness_says_yesterday() -> None:
    from datetime import datetime

    text, _ = faq_core.describe_freshness(datetime(2026, 12, 3), now=datetime(2026, 12, 4, 1, 0))

    assert text == "Corpus refreshed 2026-12-03 (yesterday)"


def test_the_shipped_corpus_records_when_it_was_scraped() -> None:
    """The committed sidecar must be where the code looks for it.

    The reader and writer share ``corpus_date_path``, so a naming mismatch with
    the committed file would keep every test green while the app silently fell
    back to the mtime it was meant to stop trusting.
    """
    from datetime import datetime

    recorded = faq_core.corpus_date_path(faq_core.DEFAULT_DATA_PATH)

    assert recorded.exists(), f"{recorded.name} is missing next to the corpus"
    scraped = datetime.fromisoformat(recorded.read_text(encoding="utf-8").strip())
    # A stamp cannot be later than the day it was written (a day of slack keeps
    # a machine behind UTC from failing a same-day re-scrape).
    assert scraped <= datetime.now() + timedelta(days=1)


def test_freshness_never_calls_a_future_stamp_today() -> None:
    from datetime import datetime

    text, stale = faq_core.describe_freshness(
        datetime(2030, 1, 1), now=datetime(2026, 12, 8)
    )

    assert "2030-01-01" in text
    assert "dated in the future" in text
    assert stale is True


def test_corpus_date_reads_the_scrape_date_ingest_recorded(tmp_path: Path) -> None:
    from datetime import datetime

    data = tmp_path / "faqs.json"
    data.write_text("[]", encoding="utf-8")
    faq_core.corpus_date_path(data).write_text("2026-12-04\n", encoding="utf-8")
    checkout = datetime(2026, 12, 8, 9, 0).timestamp()
    os.utime(data, (checkout, checkout))

    assert faq_core.corpus_date(data) == datetime(2026, 12, 4)


def test_corpus_date_falls_back_to_the_file_mtime(tmp_path: Path) -> None:
    from datetime import datetime

    data = tmp_path / "faqs.json"
    data.write_text("[]", encoding="utf-8")
    scraped = datetime(2026, 12, 4, 1, 39).timestamp()
    os.utime(data, (scraped, scraped))

    assert faq_core.corpus_date(data) == datetime.fromtimestamp(scraped)


def test_corpus_date_survives_a_hand_mangled_sidecar(tmp_path: Path) -> None:
    from datetime import datetime

    data = tmp_path / "faqs.json"
    data.write_text("[]", encoding="utf-8")
    faq_core.corpus_date_path(data).write_text("last tuesday\n", encoding="utf-8")
    scraped = datetime(2026, 12, 4, 1, 39).timestamp()
    os.utime(data, (scraped, scraped))

    assert faq_core.corpus_date(data) == datetime.fromtimestamp(scraped)


def test_an_unrecorded_date_is_not_reported_as_a_scrape(tmp_path: Path) -> None:
    from datetime import datetime

    data = tmp_path / "faqs.json"
    data.write_text("[]", encoding="utf-8")
    copied = datetime(2026, 12, 13, 9, 0).timestamp()
    os.utime(data, (copied, copied))

    assert faq_core.recorded_corpus_date(data) is None
    text, stale = faq_core.describe_freshness(
        faq_core.corpus_date(data), now=datetime(2026, 12, 13, 10, 0), recorded=False
    )

    assert text.startswith("Corpus file dated")
    assert "refreshed" not in text
    assert stale is False


def test_a_recorded_date_still_reads_as_a_refresh(tmp_path: Path) -> None:
    from datetime import datetime

    data = tmp_path / "faqs.json"
    data.write_text("[]", encoding="utf-8")
    faq_core.corpus_date_path(data).write_text("2026-12-04\n", encoding="utf-8")

    text, stale = faq_core.describe_freshness(
        faq_core.corpus_date(data), now=datetime(2026, 12, 13, 10, 0)
    )

    assert text == "Corpus refreshed 2026-12-04 (9 days ago)"
    assert stale is False
