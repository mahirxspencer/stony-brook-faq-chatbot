"""Pure FAQ ingestion and retrieval logic.

This module is importable without Streamlit and without torch: the embedding
model is imported lazily so ingestion, evaluation and the test suite can run
offline on a machine that only has numpy installed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from numpy.typing import NDArray

MODEL_NAME = "all-MiniLM-L6-v2"
# Calibrated with eval_retrieval.py over 51 paraphrases + 12 out-of-scope
# questions against the 741-entry, 45-page corpus, for the configuration the app
# ships (program labels embedded, cross-encoder rerank, label bonus): 0.50 is
# the sweep optimum (decision accuracy 0.889, 48/51 answered correctly, 4/12
# out-of-scope answered). The scale moved when labels were added to the embedded
# text, which dilutes bare-question cosine; 0.60 was the optimum for unlabelled
# embeddings.
#
# 0.55 scores 0.873 and is deliberately NOT used: everything it silently gains
# is in one band, and that band was inspected rather than argued about. Raising
# it would refuse "How much does it cost to apply?" (0.529), "SBU application
# fee amount" (0.534) and "What services are available for veterans?" (0.541)
# while only suppressing "Is there a gym on campus?" (0.533) and "How do I
# declare a double major in history?" (0.518). Three useful answers are worth
# more than two mediocre ones are worth avoiding. Re-run the sweep when
# sources.txt grows.
DEFAULT_THRESHOLD = 0.50
DEFAULT_TOP_K = 3
# Measured with eval_retrieval.py --compare over 36 paraphrases (incl. acronym
# queries) against the 163-entry corpus:
#   embedding            36/36 top-1   <- default
#   embedding+acronyms   34/36
#   hybrid (BM25 fusion) 32/36
#   hybrid+acronyms      30/36
# MiniLM already resolves campus acronyms ("SPD" -> SPD deadlines at 0.671),
# while appending their long forms pulls queries toward documents that merely
# share those words. BM25 on one-line questions promotes token-overlap matches
# over semantic ones. Both remain available for A/B work; re-run the comparison
# when the corpus grows or a reranker is added.
RETRIEVAL_MODE = "embedding"
# Reranking re-scores the embedding's top candidates with a cross-encoder, which
# reads the question and the FAQ together instead of comparing two independent
# vectors. ms-marco is trained on search relevance and is the one wired up; a
# similarity model such as stsb-distilroberta scores 0-1 and would need a
# different confidence mapping, so it was not a drop-in replacement.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 20
CONFIDENCE_MODES = ("cosine", "sigmoid", "raw")
# A question that names a program should prefer that program's page. Program
# labels make this explicit, so a shared content word adds this bonus to the
# reranker score. Measured on eval_set.json: recall@1 0.941 -> 0.961, and it is
# what recovers "What are the SPD application deadlines?" from the Biochemistry
# MS deadline entry. Stable across 1.0-3.0, so it is not a knife-edge value.
LABEL_MATCH_BONUS = 2.0
_LABEL_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "of",
        "office",
        "program",
        "services",
        "student",
        "students",
        "university",
    }
)
# A perfect 1.0 cosine is not reliably reachable with float32 dot products, so
# the UI never offers a threshold that is impossible to clear.
MAX_THRESHOLD = 0.99
# Related questions have to clear the same bar as an answer; this floor only
# stops the minimum collapsing when the confidence threshold is set near zero.
MIN_RELATED_SCORE = 0.25
_SCORE_EPSILON = 1e-6

# Answers are verbatim scraped text, so a stale knowledge base is a wrong one.
# Past this age the UI says so rather than looking identical to a fresh one.
STALE_AFTER_DAYS = 180

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_DIR / "stony_brook_faqs.json"
DEFAULT_CACHE_DIR = PROJECT_DIR / ".embedding_cache"

URL_SCHEMES = frozenset({"http", "https"})
PROMPT_KEYS = ("prompt", "Prompt", "question", "Question")
ANSWER_KEYS = ("answer", "Answer")

FALLBACK_TEXT = (
    "I could not find a sufficiently reliable answer in the FAQ database. "
    "Try rephrasing your question or contact the relevant Stony Brook department."
)


class FAQError(ValueError):
    """Base class for user-facing FAQ data problems."""


class FAQFileNotFound(FAQError, FileNotFoundError):
    """Raised when the FAQ JSON file does not exist."""


class FAQFormatError(FAQError):
    """Raised when the FAQ JSON is malformed or has the wrong shape."""


class FAQEmptyError(FAQError):
    """Raised when no usable question/answer pairs remain."""


# --------------------------------------------------------------------------- text


_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([,;:!?%.)\]])")
_ORDINAL_GLUE = re.compile(r"\b(\d+)\s+(st|nd|rd|th)\b", re.IGNORECASE)


def clean_text(value: Any) -> str:
    """Collapse whitespace, tidy punctuation and treat ``None`` as empty.

    Scraped HTML splits superscripts and punctuation into separate text nodes,
    so answers arrive as ``October 1 st .``. Normalizing that here keeps the
    stored knowledge base readable regardless of which extractor produced it.
    """
    if value is None:
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    text = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", text)
    return _ORDINAL_GLUE.sub(r"\1\2", text)


def normalize_url(value: Any) -> str | None:
    """Return an absolute http(s) URL, or ``None`` for anything unusable.

    Guards against ``None`` becoming the literal string ``"None"`` (the old
    behaviour) and against ``javascript:``-style links from scraped data.
    """
    candidate = clean_text(value)
    if not candidate:
        return None
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in URL_SCHEMES or not parsed.netloc:
        return None
    return candidate


def normalize_urls(values: Any) -> list[str]:
    """Normalize a URL field into a de-duplicated list of absolute http(s) URLs."""
    if isinstance(values, str):
        candidates: Iterable[Any] = [values]
    elif isinstance(values, (list, tuple, set)):
        candidates = values
    else:
        return []

    urls: list[str] = []
    for value in candidates:
        url = normalize_url(value)
        if url and url not in urls:
            urls.append(url)
    return urls


def _first_non_empty(entry: dict[str, Any], keys: Sequence[str]) -> str:
    """First key that has non-blank text, cleaned."""
    for key in keys:
        text = clean_text(entry.get(key))
        if text:
            return text
    return ""


def normalize_entry(entry: Any) -> dict[str, Any] | None:
    """Convert one raw FAQ object into the canonical shape, or ``None``."""
    if not isinstance(entry, dict):
        return None

    prompt = _first_non_empty(entry, PROMPT_KEYS)
    answer = _first_non_empty(entry, ANSWER_KEYS)
    if not prompt or not answer:
        return None

    normalized: dict[str, Any] = {
        "prompt": prompt,
        "answer": answer,
        "urls": normalize_urls(entry.get("urls") or entry.get("url") or []),
        "source_url": normalize_url(entry.get("source_url")) or "",
    }
    label = clean_text(entry.get("source_label"))
    if label:
        normalized["source_label"] = label
    return normalized


def embed_text(faq: dict[str, Any]) -> str:
    """The text embedded for one FAQ: its program label, then its question.

    Several programs ask the same question ("When is the application
    deadline?"). Embedding the bare question loses which program a user named,
    so the label from ``sources.txt`` is embedded in front of it.
    """
    label = clean_text(faq.get("source_label"))
    prompt = clean_text(faq.get("prompt"))
    return f"{label}: {prompt}" if label else prompt


def format_links(faq: dict[str, Any]) -> list[str]:
    """Every distinct, valid citation for one FAQ entry."""
    links: list[str] = []
    for url in normalize_urls(list(faq.get("urls") or []) + [faq.get("source_url")]):
        if url not in links:
            links.append(url)
    return links


# --------------------------------------------------------------------------- loading


@dataclass(frozen=True)
class FaqDataset:
    """A loaded FAQ file plus what was dropped while normalizing it."""

    path: Path
    faqs: list[dict[str, Any]]
    total: int
    skipped: int

    @property
    def prompts(self) -> tuple[str, ...]:
        return tuple(faq["prompt"] for faq in self.faqs)

    @property
    def embed_texts(self) -> tuple[str, ...]:
        return tuple(embed_text(faq) for faq in self.faqs)

    def summary(self) -> str:
        summary = f"{len(self.faqs)} FAQ{'s' if len(self.faqs) != 1 else ''} loaded"
        if self.skipped:
            summary += f" ({self.skipped} of {self.total} entries skipped)"
        return summary


# A container or a fresh clone rewrites the mtime of every file it copies, so a
# corpus scraped days ago would claim to have been refreshed at deploy time.
# ``ingest.py`` records the real date next to the JSON and this reads it back.
CORPUS_DATE_SUFFIX = ".date"


def corpus_date_path(data_path: str | Path) -> Path:
    """The sidecar in which ``ingest.py`` records when the corpus was scraped.

    ``stony_brook_faqs.json`` gets ``stony_brook_faqs.date`` beside it: the JSON
    suffix is replaced rather than appended, because ``.json.date`` is the kind
    of name a deploy script quietly drops.
    """
    return Path(data_path).with_suffix(CORPUS_DATE_SUFFIX)


def recorded_corpus_date(data_path: str | Path) -> datetime | None:
    """The scrape date ``ingest.py`` wrote beside the JSON, or ``None``.

    ``None`` means nothing recorded a scrape, which is not the same as fresh:
    callers use it to keep a file's own timestamp from reading as a refresh.
    """
    try:
        text = corpus_date_path(data_path).read_text(encoding="utf-8").strip()
        return datetime.fromisoformat(text)
    except (OSError, ValueError):
        return None


def corpus_date(data_path: str | Path) -> datetime:
    """When the corpus was scraped, or its mtime when nothing recorded it.

    The recorded date wins: a checkout copies the JSON and resets its mtime,
    which would otherwise report any deploy as a fresh scrape. A missing or
    hand-mangled sidecar falls back to the file rather than raising, because a
    wrong-but-approximate date beats a sidebar that cannot load.
    """
    recorded = recorded_corpus_date(data_path)
    if recorded is not None:
        return recorded
    return datetime.fromtimestamp(Path(data_path).stat().st_mtime)


def describe_freshness(
    modified: datetime, *, now: datetime | None = None, recorded: bool = True
) -> tuple[str, bool]:
    """How old the knowledge base is, and whether that age is a problem.

    ``recorded=False`` says ``modified`` is the file's own timestamp, not a
    scrape date, so the caption must not read as a refresh: copying a file sets
    its mtime, and that copy says nothing about when anyone scraped a page.
    """
    current = now or datetime.now()
    days = (current.date() - modified.date()).days
    label = "Corpus refreshed" if recorded else "Corpus file dated"
    if days < 0:
        # A stamp from the future is a clock or a hand edit, not freshness; it
        # must not read as "today" and quietly disable the staleness warning.
        return f"{label} {modified:%Y-%m-%d} (dated in the future)", True
    if days == 0:
        age = "today"
    elif days == 1:
        age = "yesterday"
    else:
        age = f"{days} days ago"
    return f"{label} {modified:%Y-%m-%d} ({age})", days >= STALE_AFTER_DAYS


def default_data_path() -> Path:
    """The FAQ file to read, overridable with ``FAQ_DATA_PATH``."""
    override = os.environ.get("FAQ_DATA_PATH")
    return Path(override) if override else DEFAULT_DATA_PATH


def default_cache_dir() -> Path:
    """Where embeddings are cached, overridable with ``FAQ_CACHE_DIR``."""
    override = os.environ.get("FAQ_CACHE_DIR")
    return Path(override) if override else DEFAULT_CACHE_DIR


def load_faqs(path: str | Path | None = None) -> FaqDataset:
    """Read and normalize a FAQ JSON file.

    Raises a :class:`FAQError` subclass for bad content and lets ``OSError``
    (for example ``PermissionError``) propagate, so callers can handle both
    explicitly instead of crashing on an unhandled exception.
    """
    data_path = Path(path) if path is not None else default_data_path()

    try:
        raw_text = data_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FAQFileNotFound(
            f"Could not find {data_path}. Put your scraped JSON file next to app.py "
            "or point FAQ_DATA_PATH at it."
        ) from exc
    except UnicodeDecodeError as exc:
        raise FAQFormatError(f"{data_path.name} is not valid UTF-8 text.") from exc

    try:
        raw_data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise FAQFormatError(
            f"{data_path.name} is not valid JSON "
            f"(line {exc.lineno}, column {exc.colno}): {exc.msg}."
        ) from exc

    if not isinstance(raw_data, list):
        raise FAQFormatError(f"{data_path.name} must contain a JSON list of FAQ objects.")

    faqs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    skipped = 0

    for raw_entry in raw_data:
        entry = normalize_entry(raw_entry)
        if entry is None:
            skipped += 1
            continue

        duplicate_key = (entry["prompt"].casefold(), entry["answer"].casefold())
        if duplicate_key in seen:
            skipped += 1
            continue

        seen.add(duplicate_key)
        faqs.append(entry)

    if not faqs:
        raise FAQEmptyError(
            f"No usable question-and-answer entries were found in {data_path.name}. "
            "Every entry needs a non-empty question and answer."
        )

    return FaqDataset(path=data_path, faqs=faqs, total=len(raw_data), skipped=skipped)


# --------------------------------------------------------------------------- embedding

_ENCODE_LOCK = threading.Lock()


def load_model(name: str = MODEL_NAME) -> Any:
    """Load the sentence-transformer model (lazy import keeps torch optional)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def encode_texts(
    texts: Sequence[str],
    model: Any | None = None,
    *,
    batch_size: int = 64,
) -> NDArray[np.float32]:
    """Encode texts into L2-normalized float32 vectors."""
    encoder = model if model is not None else load_model()
    # The cached model is shared between Streamlit session threads, so encoding
    # is serialized rather than relying on backend thread safety.
    with _ENCODE_LOCK:
        vectors = encoder.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=batch_size,
        )
    return np.atleast_2d(np.asarray(vectors, dtype=np.float32))


def fingerprint(prompts: Sequence[str], model_name: str = MODEL_NAME) -> str:
    """Stable cache key for a (model, corpus) pair."""
    digest = hashlib.sha256(model_name.encode("utf-8"))
    for prompt in prompts:
        digest.update(b"\x1f")
        digest.update(prompt.encode("utf-8"))
    return digest.hexdigest()[:16]


def build_embeddings(
    prompts: Sequence[str],
    model: Any | None = None,
    *,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    model_name: str = MODEL_NAME,
) -> NDArray[np.float32]:
    """Embed every prompt, reusing a disk cache when the corpus is unchanged."""
    prompts = tuple(prompts)
    if not prompts:
        raise FAQEmptyError("Cannot embed an empty FAQ set.")

    cache_file = Path(cache_dir) / f"{fingerprint(prompts, model_name)}.npz" if cache_dir else None
    if cache_file is None and use_cache:
        cache_file = default_cache_dir() / f"{fingerprint(prompts, model_name)}.npz"

    if use_cache and cache_file is not None and cache_file.is_file():
        try:
            with np.load(cache_file, allow_pickle=False) as payload:
                cached = np.asarray(payload["embeddings"], dtype=np.float32)
            if cached.ndim == 2 and cached.shape[0] == len(prompts):
                return cached
        except (OSError, ValueError, KeyError):
            pass  # Corrupt cache: rebuild rather than fail.

    embeddings = encode_texts(prompts, model=model)

    if use_cache and cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_file, embeddings=embeddings)
        except OSError:
            pass  # The cache is an optimization; never fail a request over it.

    return embeddings


# --------------------------------------------------------------------------- lexical

_STOPWORDS = frozenset(
    "a an and are as at be been by can could did do does for from had has have how i if in into "
    "is it its may me my of on or our should so than that the their them then there these they "
    "this to was we were what when where which who whom why will with would you your".split()
)
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

# Campus shorthand that never appears verbatim in the FAQ prompts. Expanding a
# query (for both the embedding and the lexical pass) is what makes "SPD
# deadlines" find "School of Professional Development" content.
ACRONYMS: dict[str, str] = {
    "sbu": "stony brook university",
    "spd": "school of professional development",
    "sfs": "student financial services",
    "maps": "mobility and parking services",
    "finaid": "financial aid",
    "fafsa": "free application for federal student aid",
    "tap": "tuition assistance program",
    "ceas": "college of engineering and applied sciences",
    "somas": "school of marine and atmospheric sciences",
    "coa": "cost of attendance",
    "efc": "expected family contribution",
    "topp": "time option payment plan",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with stopwords and single letters removed."""
    return [
        token
        for token in _TOKEN_PATTERN.findall(str(text).lower())
        if len(token) > 1 and token not in _STOPWORDS
    ]


def expand_query(question: str) -> str:
    """Append the long form of any campus acronyms in the question."""
    text = clean_text(question)
    expansions: list[str] = []
    for token in _TOKEN_PATTERN.findall(text.lower()):
        long_form = ACRONYMS.get(token)
        if long_form and long_form not in expansions:
            expansions.append(long_form)
    if not expansions:
        return text
    return f"{text} {' '.join(expansions)}"


@dataclass(frozen=True)
class LexicalIndex:
    """An inverted BM25 index over the FAQ questions."""

    postings: dict[str, tuple[tuple[int, int], ...]]
    idf: dict[str, float]
    doc_lengths: NDArray[np.float32]
    avg_length: float
    size: int
    k1: float = 1.5
    b: float = 0.75


def build_lexical_index(
    prompts: Sequence[str], *, k1: float = 1.5, b: float = 0.75
) -> LexicalIndex:
    """Build the BM25 index once per corpus (cheap: it only reads the questions)."""
    documents = [tokenize(prompt) for prompt in prompts]
    size = len(documents)

    term_frequencies: list[dict[str, int]] = []
    document_frequency: dict[str, int] = {}
    for tokens in documents:
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        term_frequencies.append(counts)
        for token in counts:
            document_frequency[token] = document_frequency.get(token, 0) + 1

    postings: dict[str, list[tuple[int, int]]] = {}
    for doc_index, counts in enumerate(term_frequencies):
        for token, frequency in counts.items():
            postings.setdefault(token, []).append((doc_index, frequency))

    idf = {
        token: math.log(1.0 + (size - frequency + 0.5) / (frequency + 0.5))
        for token, frequency in document_frequency.items()
    }
    lengths = np.array([len(tokens) for tokens in documents], dtype=np.float32)

    return LexicalIndex(
        postings={token: tuple(hits) for token, hits in postings.items()},
        idf=idf,
        doc_lengths=lengths,
        avg_length=float(lengths.mean()) if size else 0.0,
        size=size,
        k1=k1,
        b=b,
    )


def bm25_scores(index: LexicalIndex, query: str) -> NDArray[np.float32]:
    """BM25 score per document for a query (zero everywhere if no term matches)."""
    scores = np.zeros(index.size, dtype=np.float32)
    if index.avg_length == 0.0:
        return scores

    for term in set(tokenize(query)):
        weight = index.idf.get(term)
        hits = index.postings.get(term)
        if weight is None or hits is None:
            continue
        for doc_index, frequency in hits:
            length_norm = 1.0 - index.b + index.b * (
                float(index.doc_lengths[doc_index]) / index.avg_length
            )
            scores[doc_index] += weight * (frequency * (index.k1 + 1.0)) / (
                frequency + index.k1 * length_norm
            )

    return scores


def _reciprocal_rank_fusion(
    embedding_scores: NDArray[np.float32],
    lexical_scores: NDArray[np.float32],
    *,
    rrf_k: float = 60.0,
) -> NDArray[np.float64]:
    """Fuse two rankings by rank, so neither score scale has to be normalized."""
    fused = np.zeros(len(embedding_scores), dtype=np.float64)
    for scores in (embedding_scores, lexical_scores):
        for rank, doc_index in enumerate(np.argsort(-scores, kind="stable")):
            fused[int(doc_index)] += 1.0 / (rrf_k + rank + 1.0)
    return fused


# --------------------------------------------------------------------------- retrieval


@dataclass(frozen=True)
class Match:
    """One retrieved FAQ entry and the score it was ranked by.

    ``score`` is the cosine similarity unless a reranker was asked to supply the
    confidence, in which case it is the mapped cross-encoder score. Either way
    it is on the same scale as ``DEFAULT_THRESHOLD`` for that configuration.
    """

    faq: dict[str, Any]
    score: float
    rerank_score: float | None = None

    @property
    def prompt(self) -> str:
        return str(self.faq.get("prompt", ""))


def load_reranker(name: str = RERANK_MODEL) -> Any:
    """Load a cross-encoder (lazy import keeps torch optional)."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name)


def _sigmoid(value: float) -> float:
    """Map an unbounded relevance logit onto 0-1 for thresholding."""
    return float(1.0 / (1.0 + np.exp(-value)))


def _content_tokens(text: str) -> set[str]:
    """Words worth matching on: no stopwords, no one- and two-letter tokens."""
    words = re.findall(r"[a-z0-9]+", clean_text(text).casefold())
    return {word for word in words if len(word) > 2 and word not in _LABEL_STOPWORDS}


def label_matches(question: str, label: str) -> bool:
    """True when the question names the program the entry belongs to."""
    if not label:
        return False
    return bool(_content_tokens(question) & _content_tokens(label))


def rerank_matches(
    question: str,
    matches: Sequence[Match],
    reranker: Any,
    *,
    label_bonus: float = LABEL_MATCH_BONUS,
) -> list[Match]:
    """Re-order candidates by a cross-encoder score, best first.

    The original ``score`` is kept so callers can compare a reranked order
    against the embedding order without changing what the threshold means;
    ``rerank_score`` is the raw logit, before any label bonus.
    """
    if not matches:
        return []
    pairs = [(question, match.prompt) for match in matches]
    raw = np.asarray(reranker.predict(pairs), dtype=np.float32).reshape(-1)
    if raw.shape[0] != len(matches):
        raise FAQError(
            f"Reranker returned {raw.shape[0]} scores for {len(matches)} candidates."
        )

    ranked = raw
    if label_bonus:
        ranked = raw + np.array(
            [
                label_bonus
                if label_matches(question, str(match.faq.get("source_label", "")))
                else 0.0
                for match in matches
            ],
            dtype=np.float32,
        )

    order = sorted(range(len(matches)), key=lambda index: -float(ranked[index]))
    return [
        Match(faq=matches[index].faq, score=matches[index].score, rerank_score=float(raw[index]))
        for index in order
    ]


def apply_confidence(matches: Sequence[Match], confidence: str) -> list[Match]:
    """Replace each score with the reranker-derived confidence."""
    if confidence not in CONFIDENCE_MODES:
        raise ValueError(f"Unknown confidence mode: {confidence!r}")
    if confidence == "cosine":
        return list(matches)
    mapped: list[Match] = []
    for match in matches:
        if match.rerank_score is None:
            raise FAQError("Cannot rescore without a reranker.")
        value = match.rerank_score
        mapped.append(
            Match(
                faq=match.faq,
                score=_sigmoid(value) if confidence == "sigmoid" else value,
                rerank_score=value,
            )
        )
    return mapped


@dataclass(frozen=True)
class Answer:
    """The result of answering one user question."""

    text: str
    links: tuple[str, ...]
    alternatives: tuple[Match, ...]
    matched: Match | None

    @property
    def confident(self) -> bool:
        return self.matched is not None


def retrieve(
    question: str,
    faqs: Sequence[dict[str, Any]],
    embeddings: NDArray[np.float32],
    *,
    top_k: int = DEFAULT_TOP_K,
    model: Any | None = None,
    lexical: LexicalIndex | None = None,
    mode: str = RETRIEVAL_MODE,
    expand: bool = False,
    reranker: Any | None = None,
    confidence: str = "cosine",
    candidates: int = RERANK_CANDIDATES,
) -> list[Match]:
    """Return the ``top_k`` best FAQs, best first.

    Without a reranker, ``Match.score`` is the cosine similarity of the returned
    entry, so the abstain threshold keeps the same meaning in every mode;
    ``mode`` only changes which entries are ranked first. With ``reranker``, the
    embedding proposes ``candidates`` entries and the cross-encoder orders them;
    ``confidence`` decides whether the reported score stays cosine or becomes
    the reranker's mapped score.
    """
    if top_k <= 0 or not faqs:
        return []
    if mode not in {"embedding", "hybrid"}:
        raise ValueError(f"Unknown retrieval mode: {mode!r}")
    if confidence not in CONFIDENCE_MODES:
        raise ValueError(f"Unknown confidence mode: {confidence!r}")
    if reranker is None and confidence != "cosine":
        raise FAQError("Rescoring needs a reranker.")

    depth = max(top_k, candidates) if reranker is not None else top_k
    text = expand_query(question) if expand else clean_text(question)
    query_embedding = encode_texts([text], model=model)[0]
    # Embeddings are normalized, so the dot product is cosine similarity.
    cosine = embeddings @ query_embedding

    if mode == "embedding":
        order = np.argsort(-cosine, kind="stable")[: min(depth, len(faqs))]
    else:
        index = lexical or build_lexical_index([str(faq.get("prompt", "")) for faq in faqs])
        fused = _reciprocal_rank_fusion(cosine, bm25_scores(index, text))
        order = np.argsort(-fused, kind="stable")[: min(depth, len(faqs))]

    matches = [
        Match(faq=dict(faqs[int(index)]), score=float(cosine[int(index)])) for index in order
    ]
    if reranker is None:
        return matches[:top_k]

    return apply_confidence(rerank_matches(question, matches, reranker), confidence)[:top_k]


def related_floor(threshold: float) -> float:
    """The minimum score for a runner-up to be worth showing.

    A runner-up has to clear the same bar as an answer. A looser floor (0.6 x
    the threshold) surfaced questions the bot itself would refuse: under a 0.53
    application-fee answer it offered a 0.39 question about sport clubs. Measured
    over the 51-question eval set, this bar drops 25 of 101 sub-threshold
    suggestions and still leaves related questions on 43 of the 51 answers.
    """
    return max(MIN_RELATED_SCORE, min(threshold, MAX_THRESHOLD))


def answer_question(
    question: str,
    faqs: Sequence[dict[str, Any]],
    embeddings: NDArray[np.float32],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
    show_alternatives: bool = True,
    model: Any | None = None,
    lexical: LexicalIndex | None = None,
    lexical_mode: str = RETRIEVAL_MODE,
    expand: bool = False,
    reranker: Any | None = None,
    confidence: str = "cosine",
) -> Answer:
    """Answer a question from the FAQ corpus, or abstain when unsure."""
    matches = retrieve(
        question,
        faqs,
        embeddings,
        top_k=top_k,
        model=model,
        lexical=lexical,
        mode=lexical_mode,
        expand=expand,
        reranker=reranker,
        confidence=confidence,
    )
    floor = related_floor(threshold)
    best = matches[0] if matches else None

    if best is not None and best.score >= threshold - _SCORE_EPSILON:
        alternatives = (
            tuple(match for match in matches[1:] if match.score >= floor)
            if show_alternatives
            else ()
        )
        return Answer(
            text=best.faq["answer"],
            links=tuple(format_links(best.faq)),
            alternatives=alternatives,
            matched=best,
        )

    # When abstaining, surface anything close enough to be a useful "did you mean".
    alternatives = (
        tuple(match for match in matches if match.score >= floor) if show_alternatives else ()
    )
    return Answer(text=FALLBACK_TEXT, links=(), alternatives=alternatives, matched=None)
