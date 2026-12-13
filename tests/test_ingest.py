"""Ingestion: JSON normalization, error contract, and page parsing."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
from conftest import SAMPLE_FAQS

import faq_core
import ingest

# ------------------------------------------------------------------ normalization


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  hello \n  world  ", "hello world"),
        (None, ""),
        ("October 1 st .", "October 1st."),
        ("Deadline is 15 th ; apply now", "Deadline is 15th; apply now"),
        # Spaces before punctuation are collapsed; dashes and inner spaces stay.
        ("Call 631 : 632 - 7000", "Call 631: 632 - 7000"),
        ("Plain text stays put.", "Plain text stays put."),
    ],
)
def test_clean_text_tidies_scraped_spacing(raw: str | None, expected: str) -> None:
    assert faq_core.clean_text(raw) == expected


def test_ordinals_are_glued_not_split() -> None:
    entry = faq_core.normalize_entry(
        {"prompt": "When is the deadline?", "answer": "It is February 15 th ."}
    )
    assert entry is not None
    assert entry["answer"] == "It is February 15th."


def test_normalize_keeps_canonical_shape() -> None:
    entry = faq_core.normalize_entry(SAMPLE_FAQS[0])
    assert entry is not None
    assert set(entry) == {"prompt", "answer", "urls", "source_url"}


def test_normalize_accepts_legacy_keys() -> None:
    entry = faq_core.normalize_entry({"Prompt": "Q?", "Answer": "A.", "url": "https://x.edu/1"})
    assert entry is not None
    assert entry["prompt"] == "Q?"
    assert entry["answer"] == "A."
    assert entry["urls"] == ["https://x.edu/1"]


def test_null_source_url_does_not_become_the_string_none() -> None:
    entry = faq_core.normalize_entry({"prompt": "Q?", "answer": "A.", "source_url": None})
    assert entry is not None
    assert entry["source_url"] == ""
    assert "None" not in faq_core.format_links(entry)


def test_null_and_blank_urls_are_dropped() -> None:
    entry = faq_core.normalize_entry(
        {"prompt": "Q?", "answer": "A.", "urls": [None, "   ", "https://ok.edu/x"]}
    )
    assert entry is not None
    assert entry["urls"] == ["https://ok.edu/x"]


@pytest.mark.parametrize(
    "url",
    ["javascript:alert(1)", "data:text/html;base64,PHNjcmlwdD4=", "not-a-url", "/relative/path"],
)
def test_unsafe_or_relative_urls_are_rejected(url: str) -> None:
    assert faq_core.normalize_url(url) is None


def test_urls_are_deduplicated_and_order_preserved() -> None:
    assert faq_core.normalize_urls(["https://a.edu", "https://a.edu", "https://b.edu"]) == [
        "https://a.edu",
        "https://b.edu",
    ]


def test_entry_without_answer_is_rejected() -> None:
    assert faq_core.normalize_entry({"prompt": "Q?", "answer": "   "}) is None


def test_non_dict_entry_is_rejected() -> None:
    assert faq_core.normalize_entry(["not", "a", "dict"]) is None


def test_missing_entry_keys_never_produce_none_links() -> None:
    links = faq_core.format_links({"urls": [], "source_url": ""})
    assert links == []


# ------------------------------------------------------------------------ loading


def test_load_returns_dataset_with_telemetry(write_faqs) -> None:
    path = write_faqs(SAMPLE_FAQS + [{"prompt": "no answer"}])
    dataset = faq_core.load_faqs(path)
    assert len(dataset.faqs) == 2
    assert dataset.total == 3
    assert dataset.skipped == 1
    assert "skipped" in dataset.summary()
    assert dataset.prompts[0] == SAMPLE_FAQS[0]["prompt"]


def test_load_deduplicates_case_insensitively(write_faqs) -> None:
    path = write_faqs(
        [
            {"prompt": "How do I apply?", "answer": "Online."},
            {"prompt": "how do i APPLY?", "answer": "online."},
        ]
    )
    dataset = faq_core.load_faqs(path)
    assert len(dataset.faqs) == 1
    assert dataset.skipped == 1


def test_missing_file_raises_faq_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(faq_core.FAQFileNotFound):
        faq_core.load_faqs(tmp_path / "absent.json")


def test_missing_file_is_still_a_filenotfounderror(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        faq_core.load_faqs(tmp_path / "absent.json")


def test_non_list_root_raises_format_error(write_faqs) -> None:
    with pytest.raises(faq_core.FAQFormatError):
        faq_core.load_faqs(write_faqs({"prompt": "Q?", "answer": "A."}))


def test_invalid_json_reports_line_and_column(write_faqs) -> None:
    path = write_faqs("[{oops")
    with pytest.raises(faq_core.FAQFormatError) as info:
        faq_core.load_faqs(path)
    assert "line 1" in str(info.value)


def test_empty_list_raises_empty_error(write_faqs) -> None:
    with pytest.raises(faq_core.FAQEmptyError):
        faq_core.load_faqs(write_faqs([]))


def test_all_invalid_entries_raise_empty_error(write_faqs) -> None:
    with pytest.raises(faq_core.FAQEmptyError):
        faq_core.load_faqs(write_faqs([{"prompt": "Q?"}, "junk", 42]))


def test_non_utf8_file_raises_format_error(tmp_path: Path) -> None:
    path = tmp_path / "latin1.json"
    path.write_bytes('[{"prompt": "caf\xe9?", "answer": "A"}]'.encode("latin-1"))
    with pytest.raises(faq_core.FAQFormatError):
        faq_core.load_faqs(path)


def test_every_expected_error_is_a_faq_error_or_oserror() -> None:
    """The UI catches (FAQError, OSError); nothing else may escape load_faqs."""
    assert issubclass(faq_core.FAQFileNotFound, faq_core.FAQError)
    assert issubclass(faq_core.FAQFileNotFound, FileNotFoundError)
    assert issubclass(PermissionError, OSError)
    assert not issubclass(PermissionError, faq_core.FAQError)


def test_default_data_path_honors_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "custom.json"
    monkeypatch.setenv("FAQ_DATA_PATH", str(target))
    assert faq_core.default_data_path() == target


# ------------------------------------------------------------------- page parsing

JSON_LD_PAGE = """
<html><head>
<script type="application/ld+json">
{"@context": "https://schema.org", "@type": "FAQPage", "mainEntity": [
  {"@type": "Question", "name": "How do I apply?",
   "acceptedAnswer": {"@type": "Answer", "text": "Submit the online application."}},
  {"@type": "Question", "name": "Is there a fee?",
   "acceptedAnswer": {"@type": "Answer", "text": "Yes, a non-refundable fee."}}
]}
</script></head><body></body></html>
"""

GRAPH_PAGE = """
<script type="application/ld+json">
{"@graph": [{"@type": "WebPage"}, {"@type": "FAQPage", "mainEntity": [
  {"name": "What is SBU?", "acceptedAnswer": {"text": "A university."}}
]}]}
</script>
"""

BROKEN_LD_PAGE = """
<script type="application/ld+json">{not json at all}</script>
<dl><dt>Where are the FAQs?</dt><dd>On the department site.</dd></dl>
"""


def test_json_ld_faqpage_is_parsed() -> None:
    entries = ingest.parse_faq_page(JSON_LD_PAGE, "https://x.edu/faq")
    assert [entry["prompt"] for entry in entries] == ["How do I apply?", "Is there a fee?"]
    assert entries[0]["answer"] == "Submit the online application."
    assert entries[0]["urls"] == ["https://x.edu/faq"]
    assert entries[0]["source_url"] == "https://x.edu/faq"


def test_json_ld_graph_is_walked() -> None:
    entries = ingest.parse_faq_page(GRAPH_PAGE, "https://x.edu/faq")
    assert [entry["prompt"] for entry in entries] == ["What is SBU?"]


def test_broken_json_ld_falls_back_to_definition_lists() -> None:
    entries = ingest.parse_faq_page(BROKEN_LD_PAGE, "https://x.edu/faq")
    assert [entry["prompt"] for entry in entries] == ["Where are the FAQs?"]


def test_page_without_faq_markup_yields_nothing() -> None:
    assert ingest.parse_faq_page("<html><body><p>hi</p></body></html>", "https://x.edu") == []


def test_merge_deduplicates_on_question() -> None:
    existing = [SAMPLE_FAQS[0]]
    incoming = [SAMPLE_FAQS[0], SAMPLE_FAQS[1], {"prompt": "  ", "answer": "x"}]
    merged, added = ingest.merge_faqs(existing, incoming)
    assert len(merged) == 2
    assert added == 1


def test_dry_run_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ingest, "fetch_page", lambda url, timeout: JSON_LD_PAGE)
    out = tmp_path / "out.json"

    exit_code = ingest.main(["--url", "https://x.edu/faq", "--out", str(out), "--dry-run"])

    assert exit_code == 0
    assert not out.exists()
    assert not faq_core.corpus_date_path(out).exists()
    assert "Dry run" in capsys.readouterr().out


def test_write_path_produces_valid_knowledge_base(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ingest, "fetch_page", lambda url, timeout: JSON_LD_PAGE)
    out = tmp_path / "out.json"

    assert ingest.main(["--url", "https://x.edu/faq", "--out", str(out)]) == 0

    written = json.loads(out.read_text(encoding="utf-8"))
    assert len(written) == 2
    assert faq_core.load_faqs(out).total == 2
    assert (
        faq_core.corpus_date_path(out).read_text(encoding="utf-8").strip()
        == datetime.now().date().isoformat()
    )


def test_a_run_that_scraped_nothing_does_not_stamp_a_fresh_date(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An all-failed run rewrites the merged JSON, so it must not look like a refresh."""
    out = tmp_path / "out.json"
    out.write_text(json.dumps(SAMPLE_FAQS), encoding="utf-8")
    faq_core.corpus_date_path(out).write_text("2026-01-05\n", encoding="utf-8")

    def boom(url: str, timeout: float) -> str:
        raise OSError("connection refused")

    monkeypatch.setattr(ingest, "fetch_page", boom)

    assert ingest.main(["--url", "https://x.edu/faq", "--out", str(out)]) == 1
    assert (
        faq_core.corpus_date_path(out).read_text(encoding="utf-8").strip()
        == "2026-01-05"
    )


def _fetch_with_one_dead_page(url: str, timeout: float) -> str:
    if "dead" in url:
        raise OSError("404 Client Error")
    return JSON_LD_PAGE


def test_a_partial_replace_leaves_the_corpus_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rebuilding from the pages it read would delete the entries of the one it did not."""
    out = tmp_path / "out.json"
    before = json.dumps(SAMPLE_FAQS) + "\n"
    out.write_text(before, encoding="utf-8")
    faq_core.corpus_date_path(out).write_text("2026-01-05\n", encoding="utf-8")
    monkeypatch.setattr(ingest, "fetch_page", _fetch_with_one_dead_page)

    code = ingest.main(
        [
            "--url",
            "https://x.edu/dead",
            "--url",
            "https://x.edu/faq",
            "--out",
            str(out),
            "--replace",
        ]
    )

    assert code == 1
    assert out.read_text(encoding="utf-8") == before
    assert faq_core.corpus_date_path(out).read_text(encoding="utf-8").strip() == "2026-01-05"
    assert "left untouched" in capsys.readouterr().err


def test_a_partial_merge_writes_what_it_got_but_not_a_new_date(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Merging only adds entries, so it may write; the date still waits for a clean run."""
    out = tmp_path / "out.json"
    out.write_text(json.dumps(SAMPLE_FAQS), encoding="utf-8")
    faq_core.corpus_date_path(out).write_text("2026-01-05\n", encoding="utf-8")
    monkeypatch.setattr(ingest, "fetch_page", _fetch_with_one_dead_page)

    code = ingest.main(
        ["--url", "https://x.edu/dead", "--url", "https://x.edu/faq", "--out", str(out)]
    )

    assert code == 1
    written = json.loads(out.read_text(encoding="utf-8"))
    assert len(written) > len(SAMPLE_FAQS)
    assert faq_core.corpus_date_path(out).read_text(encoding="utf-8").strip() == "2026-01-05"
    assert "the corpus date stays" in capsys.readouterr().err


def test_a_clean_run_advances_an_old_date(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "out.json"
    out.write_text(json.dumps(SAMPLE_FAQS), encoding="utf-8")
    faq_core.corpus_date_path(out).write_text("2026-01-05\n", encoding="utf-8")
    monkeypatch.setattr(ingest, "fetch_page", lambda url, timeout: JSON_LD_PAGE)

    assert ingest.main(["--url", "https://x.edu/faq", "--out", str(out)]) == 0
    assert (
        faq_core.corpus_date_path(out).read_text(encoding="utf-8").strip()
        == datetime.now().date().isoformat()
    )


def test_a_page_that_yields_no_entries_also_holds_the_date_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A silent markup change is a failed page, not a clean one."""
    out = tmp_path / "out.json"
    faq_core.corpus_date_path(out).write_text("2026-01-05\n", encoding="utf-8")

    def fetch(url: str, timeout: float) -> str:
        if "empty" in url:
            return "<html><body><p>redesigned, no FAQ markup</p></body></html>"
        return JSON_LD_PAGE

    monkeypatch.setattr(ingest, "fetch_page", fetch)

    code = ingest.main(
        ["--url", "https://x.edu/good", "--url", "https://x.edu/empty", "--out", str(out)]
    )

    assert code == 1
    assert faq_core.corpus_date_path(out).read_text(encoding="utf-8").strip() == "2026-01-05"


def test_a_date_that_cannot_be_written_is_reported_not_raised(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The JSON is already written by then; a traceback would bury the reason."""
    out = tmp_path / "out.json"
    unwritable = tmp_path / "absent" / "corpus.date"
    monkeypatch.setattr(ingest, "fetch_page", lambda url, timeout: JSON_LD_PAGE)
    monkeypatch.setattr(faq_core, "corpus_date_path", lambda path: unwritable)

    assert ingest.main(["--url", "https://x.edu/faq", "--out", str(out)]) == 1
    assert out.exists()
    assert "Could not record the corpus date" in capsys.readouterr().err


def test_fetch_failure_is_reported_and_does_not_abort(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(url: str, timeout: float) -> str:
        raise OSError("connection refused")

    monkeypatch.setattr(ingest, "fetch_page", boom)
    out = tmp_path / "out.json"

    assert ingest.main(["--url", "https://x.edu/faq", "--out", str(out)]) == 1
    assert "connection refused" in capsys.readouterr().err
