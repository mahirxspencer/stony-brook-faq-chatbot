"""Extraction strategies against markup shapes found on the real FAQ pages."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import faq_core
import ingest

# Copied from https://www.stonybrook.edu/commcms/spd/admissions/faq.php (trimmed).
ACCORDION_PAGE = """
<div class="content-wrapper clearfix"><div class="content">
<ul class="accordion-controls drop-accordion drop-accordion-1 clearfix">
  <li class="item">
    <button aria-controls="content-d19e106" aria-expanded="false"
            class="acc-open-button" id="accordion-control-d19e106">
      <span class="label"><i class="fa fa-plus-circle"></i>
        How can I submit an application?</span>
    </button>
    <div aria-hidden="true" class="accordion-content clearfix" id="content-d19e106">
      <div class="content-wrap"><p>All applications must be completed online.
        Start an <a href="https://example.edu/apply">online application account</a> first.</p></div>
    </div>
  </li>
  <li class="item">
    <button aria-controls="content-2" aria-expanded="false" class="acc-open-button">
      <span class="label">What is the application fee?</span>
    </button>
    <div aria-hidden="true" class="accordion-content clearfix" id="content-2">
      <p>A non-refundable application fee is required with every submission.</p>
    </div>
  </li>
</ul>
</div></div>
"""

ACCORDION_NO_TARGET_ID = """
<div class="accordion">
  <div>
    <button class="acc-toggle" aria-expanded="false">Where do I send transcripts?</button>
    <div class="panel-body">Send official transcripts directly to the admissions office.</div>
  </div>
</div>
"""

HEADING_PAGE = """
<h4>What graduate business programs does the College of Business offer?</h4>
<p>The College of Business offers three AACSB-accredited graduate programs.</p>
<p>They can be completed in one to two years.</p>
<h4>Next unrelated section</h4>
<p>This paragraph belongs to a different section and must not be folded in.</p>
<h4>Admissions &amp; Requirements</h4>
<p>A heading without a question mark is a section title, not a question.</p>
"""

NAV_QUESTION_PAGE = """
<nav><h3>Need help?</h3></nav>
<p>Short.</p>
"""


def test_accordion_pairs_toggle_with_panel() -> None:
    entries = ingest.parse_faq_page(ACCORDION_PAGE, "https://x.edu/faq")

    assert [entry["prompt"] for entry in entries] == [
        "How can I submit an application?",
        "What is the application fee?",
    ]
    first = entries[0]
    assert "All applications must be completed online." in first["answer"]
    assert "online application account" in first["answer"]
    assert first["source_url"] == "https://x.edu/faq"


def test_accordion_question_excludes_icon_markup() -> None:
    entries = ingest.extract_accordion_faqs(ACCORDION_PAGE, "https://x.edu/faq")
    assert not entries[0]["prompt"].startswith("fa")


def test_accordion_falls_back_to_next_sibling_panel() -> None:
    entries = ingest.extract_accordion_faqs(ACCORDION_NO_TARGET_ID, "https://x.edu/faq")
    assert [entry["prompt"] for entry in entries] == ["Where do I send transcripts?"]
    assert "official transcripts" in entries[0]["answer"]


def test_heading_pairs_stop_at_the_next_heading() -> None:
    entries = ingest.extract_heading_faqs(HEADING_PAGE, "https://x.edu/faq")

    assert [entry["prompt"] for entry in entries] == [
        "What graduate business programs does the College of Business offer?"
    ]
    answer = entries[0]["answer"]
    assert "AACSB-accredited" in answer
    assert "one to two years" in answer
    assert "different section" not in answer


def test_navigation_heading_is_not_mistaken_for_an_answer() -> None:
    assert ingest.parse_faq_page(NAV_QUESTION_PAGE, "https://x.edu/faq") == []


def test_strategy_is_reported() -> None:
    assert ingest.extract_with_strategy(ACCORDION_PAGE, "https://x.edu/faq")[0] == "accordion"
    assert ingest.extract_with_strategy(HEADING_PAGE, "https://x.edu/faq")[0] == "headings"
    assert ingest.extract_with_strategy("<p>nothing here</p>", "https://x.edu/faq")[0] == "none"


def test_json_ld_wins_over_heuristics() -> None:
    page = (
        '<script type="application/ld+json">{"@type": "FAQPage", "mainEntity": '
        '[{"name": "Structured question?", "acceptedAnswer": {"text": "Structured answer."}}]}'
        "</script>" + ACCORDION_PAGE
    )
    assert ingest.extract_with_strategy(page, "https://x.edu/faq")[0] == "json-ld"


def test_replace_mode_rebuilds_instead_of_merging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "out.json"
    stale = [{"prompt": "A question whose page is gone?", "answer": "Stale answer text here."}]
    out.write_text(json.dumps(stale), encoding="utf-8")
    monkeypatch.setattr(ingest, "fetch_page", lambda url, timeout: ACCORDION_PAGE)

    assert ingest.main(["--url", "https://x.edu/faq", "--out", str(out), "--replace"]) == 0

    written = json.loads(out.read_text(encoding="utf-8"))
    prompts = [entry["prompt"] for entry in written]
    assert "A question whose page is gone?" not in prompts
    assert len(written) == 2


def test_merge_mode_keeps_existing_entries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "out.json"
    kept = [{"prompt": "An existing question?", "answer": "An existing answer that stays."}]
    out.write_text(json.dumps(kept), encoding="utf-8")
    monkeypatch.setattr(ingest, "fetch_page", lambda url, timeout: ACCORDION_PAGE)

    assert ingest.main(["--url", "https://x.edu/faq", "--out", str(out)]) == 0

    prompts = [entry["prompt"] for entry in json.loads(out.read_text(encoding="utf-8"))]
    assert prompts[0] == "An existing question?"
    assert len(prompts) == 3


# Bootstrap accordion items whose panels reuse the same id per section, as the
# real oea-accessibility page does. Global id lookups attach the wrong answer.
DUPLICATE_ID_ACCORDION = """
<div class="accordion">
  <div class="accordion-item">
    <h4 class="accordion-header">
      <button class="accordion-button collapsed" aria-controls="panel-1"
              data-bs-target="#panel-1">First question about housing?</button>
    </h4>
    <div class="accordion-collapse collapse" id="panel-1">
      First answer, about residence halls.
    </div>
  </div>
  <div class="accordion-item">
    <h4 class="accordion-header">
      <button class="accordion-button collapsed" aria-controls="panel-1"
              data-bs-target="#panel-1">Second question about dining?</button>
    </h4>
    <div class="accordion-collapse collapse" id="panel-1">
      Second answer, about meal plans.
    </div>
  </div>
</div>
"""


def test_accordion_items_pair_each_heading_with_its_own_panel() -> None:
    entries = ingest.extract_accordion_items(DUPLICATE_ID_ACCORDION, "https://x.edu/faq")

    assert [entry["prompt"] for entry in entries] == [
        "First question about housing?",
        "Second question about dining?",
    ]
    assert entries[0]["answer"] == "First answer, about residence halls."
    assert entries[1]["answer"] == "Second answer, about meal plans."


def test_accordion_items_never_answer_with_the_question_itself() -> None:
    html = """
    <div class="accordion-item">
      <h4>Question with no ids at all?</h4>
      <div class="accordion-collapse collapse">Answer reached structurally.</div>
    </div>
    """

    entries = ingest.extract_accordion_items(html, "https://x.edu/faq")

    assert entries[0]["answer"] == "Answer reached structurally."
    assert entries[0]["prompt"] != entries[0]["answer"]


def test_panel_lookup_prefers_the_nearest_matching_id() -> None:
    soup = __import__("bs4").BeautifulSoup(DUPLICATE_ID_ACCORDION, "html.parser")
    second = soup.find_all("button")[1]

    assert ingest._panel_of(second, soup).get_text(strip=True) == "Second answer, about meal plans."


def test_structural_extraction_runs_before_button_heuristics() -> None:
    names = [name for name, _ in ingest.STRATEGIES]

    assert names.index("accordion-item") < names.index("accordion")
    assert names.index("accordion-item") < names.index("headings")


def test_url_list_file_ignores_blanks_and_comments(tmp_path: Path) -> None:
    path = tmp_path / "sources.txt"
    path.write_text(
        "# a comment\n\nhttps://a.edu/1\n  https://b.edu/2  # trailing note\n", encoding="utf-8"
    )

    assert ingest.read_url_list(path) == ["https://a.edu/1", "https://b.edu/2"]


def test_source_list_parses_labels(tmp_path: Path) -> None:
    path = tmp_path / "sources.txt"
    path.write_text(
        "https://a.edu/1 | Program A\nhttps://b.edu/2\n# comment\nhttps://c.edu/3 |   \n",
        encoding="utf-8",
    )

    assert ingest.read_sources(path) == [
        ("https://a.edu/1", "Program A"),
        ("https://b.edu/2", None),
        ("https://c.edu/3", None),
    ]
    assert ingest.read_url_list(path) == ["https://a.edu/1", "https://b.edu/2", "https://c.edu/3"]


def test_labels_are_written_onto_every_entry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(ingest, "fetch_page", lambda url, timeout: ACCORDION_PAGE)
    sources = tmp_path / "sources.txt"
    sources.write_text("https://a.edu/faq | Program A\n", encoding="utf-8")
    out = tmp_path / "out.json"

    assert ingest.main(["--from-file", str(sources), "--out", str(out), "--replace"]) == 0

    entries = json.loads(out.read_text(encoding="utf-8"))
    assert [entry["source_label"] for entry in entries] == ["Program A", "Program A"]


def test_main_accepts_a_url_list_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ingest, "fetch_page", lambda url, timeout: ACCORDION_PAGE)
    sources = tmp_path / "sources.txt"
    sources.write_text("https://a.edu/faq\n", encoding="utf-8")
    out = tmp_path / "out.json"

    assert ingest.main(["--from-file", str(sources), "--out", str(out), "--replace"]) == 0

    assert len(json.loads(out.read_text(encoding="utf-8"))) == 2


def test_main_requires_a_source(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        ingest.main(["--out", str(tmp_path / "out.json")])


def test_missing_url_list_file_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = ingest.main(
        ["--from-file", str(tmp_path / "absent.txt"), "--out", str(tmp_path / "o.json")]
    )

    assert exit_code == 1
    assert "Could not read" in capsys.readouterr().err


def test_scraped_output_loads_as_a_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "out.json"
    monkeypatch.setattr(ingest, "fetch_page", lambda url, timeout: ACCORDION_PAGE)
    ingest.main(["--url", "https://x.edu/faq", "--out", str(out), "--replace"])

    dataset = faq_core.load_faqs(out)
    assert len(dataset.faqs) == 2
    assert dataset.skipped == 0
    assert all(entry["urls"] for entry in dataset.faqs)


def test_page_with_no_entries_reports_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ingest, "fetch_page", lambda url, timeout: "<p>no faq here</p>")
    out = tmp_path / "out.json"

    assert ingest.main(["--url", "https://x.edu/faq", "--out", str(out)]) == 1
    assert not out.exists()
    captured = capsys.readouterr()
    assert "[warn]" in captured.out
    assert "No FAQ entries found" in captured.err
