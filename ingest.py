"""Turn FAQ web pages into ``stony_brook_faqs.json``.

Four extraction strategies are tried per page, most reliable first. The first one
that yields entries wins, and the CLI reports which one matched:

1. ``application/ld+json`` ``FAQPage`` structured data (what search engines read).
2. Accordions: a toggle button (``.acc-open-button``, ``aria-expanded``) paired
   with its panel (``[aria-controls]`` target or the next content block).
3. Question headings (``<h3>…?</h3>``) followed by their paragraphs.
4. Definition lists (``<dl><dt>question</dt><dd>answer</dd></dl>``).

Usage::

    python ingest.py --url https://www.stonybrook.edu/commcms/spd/admissions/faq.php
    python ingest.py --url URL --dry-run        # parse and report, write nothing
    python ingest.py --url URL --replace        # rebuild instead of merging
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from bs4.element import Tag

import faq_core

DEFAULT_OUT = faq_core.DEFAULT_DATA_PATH
USER_AGENT = "stony-brook-faq-chatbot/0.2 (+https://github.com/)"

_TOGGLE_CLASS = re.compile(r"acc|accordion|toggle|collaps|expand", re.I)
_PANEL_CLASS = re.compile(r"accordion|content|panel|answer|body", re.I)
# Structural FAQ items: <div class="accordion-item"><h4>Q</h4><div class="collapse">A</div>.
_ITEM_CLASS = re.compile(r"accordion-item|faq-item|acc-item|accordion__item", re.I)
_PANEL_STRICT = re.compile(
    r"accordion-(body|collapse|content)|acc-content|faq-answer|panel-body|\bcollapse\b", re.I
)
_HEADING_TAGS = ("h2", "h3", "h4", "h5")
MAX_QUESTION_CHARS = 240
MIN_ANSWER_CHARS = 20


# --------------------------------------------------------------------------- helpers


def _walk_json_ld(node: Any) -> Iterable[dict[str, Any]]:
    """Yield every dict inside a JSON-LD payload (list, @graph or nested)."""
    if isinstance(node, list):
        for item in node:
            yield from _walk_json_ld(item)
    elif isinstance(node, dict):
        yield node
        if "@graph" in node:
            yield from _walk_json_ld(node["@graph"])


def _answer_text(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    if isinstance(value, dict):
        value = value.get("text") or value.get("name") or ""
    return faq_core.clean_text(value)


def _entry(prompt: str, answer: str, page_url: str) -> dict[str, Any]:
    return {
        "prompt": faq_core.clean_text(prompt),
        "answer": faq_core.clean_text(answer),
        "urls": [page_url],
        "source_url": page_url,
    }


def _usable(prompt: str, answer: str, *, min_answer: int = MIN_ANSWER_CHARS) -> bool:
    """Reject navigation noise and one-word stubs.

    Structured data is trusted with a short answer; markup heuristics need a
    longer one, because every unfinished accordion on the page also looks like
    a candidate.
    """
    if not prompt or not answer:
        return False
    if len(prompt) > MAX_QUESTION_CHARS or len(answer) < min_answer:
        return False
    if not prompt.endswith("?") and len(prompt) < 12:
        return False
    return True


def _dedupe(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for entry in entries:
        key = entry["prompt"].casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(entry)
    return unique


# ------------------------------------------------------------------------ strategies


def extract_json_ld_faqs(html: str, page_url: str) -> list[dict[str, Any]]:
    """Extract FAQPage entries from ``application/ld+json`` blocks."""
    soup = BeautifulSoup(html, "html.parser")
    entries: list[dict[str, Any]] = []

    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue  # A broken block must not abort the whole page.

        for node in _walk_json_ld(payload):
            node_type = node.get("@type")
            types = node_type if isinstance(node_type, list) else [node_type]
            if not any(str(kind).casefold() == "faqpage" for kind in types):
                continue
            for question in node.get("mainEntity") or []:
                if not isinstance(question, dict):
                    continue
                answer = question.get("acceptedAnswer") or question.get("suggestedAnswer")
                entry = _entry(question.get("name", ""), _answer_text(answer), page_url)
                if _usable(entry["prompt"], entry["answer"], min_answer=5):
                    entries.append(entry)

    return _dedupe(entries)


def _question_of(button: Tag) -> str:
    """Toggle text, ignoring decorative icon markup inside the label span."""
    label = button.find(class_="label")
    source = label if label is not None else button
    return faq_core.clean_text(source.get_text(" ", strip=True))


def _toggle_target(button: Tag) -> str | None:
    """The id a toggle points at: aria-controls, data-bs-target/data-target or href."""
    for attribute in ("aria-controls", "data-bs-target", "data-target"):
        value = button.get(attribute)
        if value:
            return str(value).lstrip("#")
    href = button.get("href")
    if href and str(href).startswith("#"):
        return str(href)[1:]
    return None


def _panel_of(button: Tag, soup: BeautifulSoup) -> Tag | None:
    """The panel a toggle controls, resolved inside its own item first.

    Ids repeat across a page (the same panel id is reused for desktop and sticky
    copies), so a global ``find(id=...)`` can attach a question to somebody
    else's answer. Scoping to the enclosing item prevents that.
    """
    target_id = _toggle_target(button)
    if target_id:
        # Innermost ancestor that holds the target wins: ids repeat per section.
        for ancestor in [button, *button.parents]:
            panel = ancestor.find(id=target_id)
            if isinstance(panel, Tag) and panel is not button:
                return panel

    for sibling in button.next_siblings:
        if not isinstance(sibling, Tag):
            continue
        classes = " ".join(sibling.get("class") or [])
        if sibling.name in {"button", "a"}:
            continue
        if _PANEL_CLASS.search(classes) or sibling.name in {"div", "section", "ul", "ol"}:
            return sibling

    return None


def extract_accordion_items(html: str, page_url: str) -> list[dict[str, Any]]:
    """Pair each FAQ item container's heading with its own panel.

    This is the most reliable markup strategy: it never resolves ids, so pages
    that reuse the same panel id in several sections still pair correctly.
    """
    soup = BeautifulSoup(html, "html.parser")
    entries: list[dict[str, Any]] = []

    for item in soup.find_all(True, class_=_ITEM_CLASS):
        heading = item.find(list(_HEADING_TAGS))
        toggle = item.find(["button", "a"])

        prompt = faq_core.clean_text(heading.get_text(" ", strip=True)) if heading else ""
        if not prompt and toggle is not None:
            prompt = faq_core.clean_text(toggle.get_text(" ", strip=True))

        panel: Tag | None = _panel_of(toggle, soup) if toggle is not None else None
        if panel is None:
            panel = next(
                (
                    node
                    for node in item.find_all(True, class_=_PANEL_STRICT)
                    if node is not heading and node.name not in ("button", "a")
                ),
                None,
            )

        if panel is None:
            continue

        entry = _entry(prompt, panel.get_text(" ", strip=True), page_url)
        if _usable(entry["prompt"], entry["answer"]):
            entries.append(entry)

    return _dedupe(entries)


def extract_accordion_faqs(html: str, page_url: str) -> list[dict[str, Any]]:
    """Pair accordion toggles with their panels."""
    soup = BeautifulSoup(html, "html.parser")
    entries: list[dict[str, Any]] = []

    for button in soup.find_all("button"):
        classes = " ".join(button.get("class") or [])
        if not (_TOGGLE_CLASS.search(classes) or button.has_attr("aria-expanded")):
            continue

        panel = _panel_of(button, soup)
        if panel is None:
            continue

        entry = _entry(_question_of(button), panel.get_text(" ", strip=True), page_url)
        if _usable(entry["prompt"], entry["answer"]):
            entries.append(entry)

    return _dedupe(entries)


def extract_heading_faqs(html: str, page_url: str) -> list[dict[str, Any]]:
    """Read ``<h3>Question?</h3>`` followed by paragraphs, stopping at the next heading."""
    soup = BeautifulSoup(html, "html.parser")
    entries: list[dict[str, Any]] = []

    for heading in soup.find_all(_HEADING_TAGS):
        prompt = faq_core.clean_text(heading.get_text(" ", strip=True))
        if not prompt.endswith("?"):
            continue

        parts: list[str] = []
        for sibling in heading.next_siblings:
            if not isinstance(sibling, Tag):
                continue
            if sibling.name in _HEADING_TAGS:
                break
            text = sibling.get_text(" ", strip=True)
            if text:
                parts.append(text)

        entry = _entry(prompt, " ".join(parts), page_url)
        if _usable(entry["prompt"], entry["answer"]):
            entries.append(entry)

    return _dedupe(entries)


def extract_definition_list_faqs(html: str, page_url: str) -> list[dict[str, Any]]:
    """Fallback: read ``<dt>``/``<dd>`` pairs from definition lists."""
    soup = BeautifulSoup(html, "html.parser")
    entries: list[dict[str, Any]] = []

    for term in soup.find_all("dt"):
        definition = term.find_next_sibling("dd")
        if not isinstance(definition, Tag):
            continue
        entry = _entry(
            term.get_text(" ", strip=True),
            definition.get_text(" ", strip=True),
            page_url,
        )
        if _usable(entry["prompt"], entry["answer"]):
            entries.append(entry)

    return _dedupe(entries)


STRATEGIES: tuple[tuple[str, Callable[[str, str], list[dict[str, Any]]]], ...] = (
    ("json-ld", extract_json_ld_faqs),
    ("accordion-item", extract_accordion_items),
    ("accordion", extract_accordion_faqs),
    ("headings", extract_heading_faqs),
    ("definition-list", extract_definition_list_faqs),
)


def extract_with_strategy(html: str, page_url: str) -> tuple[str, list[dict[str, Any]]]:
    """First strategy that yields entries wins. Returns (strategy name, entries)."""
    for name, extractor in STRATEGIES:
        entries = extractor(html, page_url)
        if entries:
            return name, entries
    return "none", []


def parse_faq_page(html: str, page_url: str) -> list[dict[str, Any]]:
    """Parse one page with the best strategy that matches it."""
    return extract_with_strategy(html, page_url)[1]


# --------------------------------------------------------------------------- merging


def merge_faqs(
    existing: Sequence[dict[str, Any]],
    incoming: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Merge entries, de-duplicating on the question text. Returns (merged, added)."""
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    existing_keys = {
        faq_core.clean_text(entry.get("prompt")).casefold()
        for entry in existing
        if faq_core.clean_text(entry.get("prompt"))
    }

    for entry in list(existing) + list(incoming):
        normalized = faq_core.normalize_entry(entry)
        if normalized is None:
            continue
        key = normalized["prompt"].casefold()
        if key in seen:
            continue
        seen.add(key)
        merged.append(normalized)

    added = sum(1 for entry in merged if entry["prompt"].casefold() not in existing_keys)
    return merged, added


def fetch_page(url: str, timeout: float) -> str:
    import requests

    response = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    return response.text


def read_sources(path: Path) -> list[tuple[str, str | None]]:
    """Read ``URL`` or ``URL | label`` per line, ignoring blanks and comments.

    The label becomes the entry's ``source_label``: a short program name. It is
    what lets retrieval tell apart the near-identical questions several
    programs ask ("When is the application deadline?").
    """
    sources: list[tuple[str, str | None]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        candidate = line.split("#", 1)[0].strip()
        if not candidate:
            continue
        url, _, label = candidate.partition("|")
        url = url.strip()
        if url:
            sources.append((url, label.strip() or None))
    return sources


def read_url_list(path: Path) -> list[str]:
    """Read just the URLs from a source list."""
    return [url for url, _ in read_sources(path)]


def read_existing(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [entry for entry in raw if isinstance(entry, dict)] if isinstance(raw, list) else []


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="faq-ingest",
        description="Scrape FAQ pages into the chatbot's JSON knowledge base.",
    )
    parser.add_argument("--url", action="append", help="FAQ page URL (repeatable).")
    parser.add_argument(
        "--from-file",
        help="File with one URL per line (blank lines and # comments ignored).",
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output JSON path.")
    parser.add_argument("--timeout", type=float, default=20.0, help="Per-page timeout in seconds.")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Rebuild the file from the scraped pages instead of merging with it.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and report, but do not write the output file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    sources: list[tuple[str, str | None]] = [(url, None) for url in (args.url or [])]
    if args.from_file:
        try:
            sources.extend(read_sources(Path(args.from_file)))
        except OSError as error:
            print(f"Could not read {args.from_file}: {error}", file=sys.stderr)
            return 1
    if not sources:
        parser.error("provide --url or --from-file")

    out_path = Path(args.out)
    existing = [] if args.replace else read_existing(out_path)
    scraped: list[dict[str, Any]] = []
    failures = 0

    for url, source_label in sources:
        try:
            html = fetch_page(url, args.timeout)
        except Exception as error:  # noqa: BLE001 - report and continue with other URLs
            print(f"[skip] {url}: {type(error).__name__}: {error}", file=sys.stderr)
            failures += 1
            continue

        strategy, entries = extract_with_strategy(html, url)
        if source_label:
            for entry in entries:
                entry["source_label"] = source_label
        detail = f"{len(entries)} entries via {strategy}"
        print(f"[{'ok' if entries else 'warn'}]   {url}: {detail}")
        if not entries:
            failures += 1
        scraped.extend(entries)

    merged, added = merge_faqs(existing, scraped)
    if not merged:
        print("No FAQ entries found; nothing written.", file=sys.stderr)
        return 1

    for entry in merged[:3]:
        print(f"  - {entry['prompt'][:70]}")

    if args.dry_run:
        print(f"Dry run: {len(merged)} entries ({added} new); {out_path} untouched.")
        return 0 if not failures else 1

    # A failed page is a hole in the corpus. Merging only adds entries, so
    # writing it is safe; --replace rebuilds the file from the pages it read,
    # so writing that would delete the entries of every page that failed.
    if failures and args.replace:
        print(
            f"{failures} page(s) failed; {out_path} left untouched rather than "
            "replaced with a partial scrape. Fix or remove the page, then re-run.",
            file=sys.stderr,
        )
        return 1

    out_path.write_text(
        json.dumps(merged, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(merged)} entries to {out_path} ({added} new).")

    # Frozen next to the JSON so a fresh clone cannot pass a copied file off as
    # freshly scraped; see faq_core.corpus_date. Only a run that read every
    # listed page may move the date: a partial merge writes entries it never
    # covered the rest of the corpus for, so today's date would overstate it.
    if failures:
        print(
            f"{failures} page(s) failed; the corpus date stays as it was. "
            "Fix or remove the page, then re-run to record a refresh.",
            file=sys.stderr,
        )
        return 1
    try:
        faq_core.corpus_date_path(out_path).write_text(
            datetime.now().date().isoformat() + "\n", encoding="utf-8"
        )
    except OSError as error:
        # The JSON is already newer than the date now; say so instead of
        # raising a traceback that buries the reason the caption lags.
        print(f"Could not record the corpus date: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
