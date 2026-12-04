"""Measure retrieval quality and calibrate the confidence threshold.

The golden set in ``eval_set.json`` lists in-scope questions (with the FAQ they
must retrieve) and out-of-scope questions (which must be refused). Running this
turns the default threshold from a guess into a measured choice::

    python eval_retrieval.py
    python eval_retrieval.py --thresholds 0.35 0.40 0.45 0.50
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faq_core

DEFAULT_EVAL_SET = Path(__file__).resolve().parent / "eval_set.json"
DEFAULT_THRESHOLDS = (0.30, 0.35, 0.40, 0.42, 0.45, 0.50, 0.55, 0.60, 0.70)
MO_DEFAULT = "embedding"


@dataclass(frozen=True)
class SweepRow:
    threshold: float
    answered_in_scope: int
    correct_answers: int
    false_answers: int
    decision_accuracy: float


@dataclass(frozen=True)
class EvalReport:
    in_scope: int
    out_of_scope: int
    recall_at_1: float
    mrr: float
    sweep: tuple[SweepRow, ...] = ()

    def best_row(self) -> SweepRow | None:
        if not self.sweep:
            return None
        # Prefer decision accuracy, then the higher threshold (more abstaining).
        return max(self.sweep, key=lambda row: (row.decision_accuracy, row.threshold))


def _matches(prompt: str, expected: str) -> bool:
    return prompt.casefold() == expected.casefold()


def _question(item: str | dict[str, str]) -> str:
    """A question from an eval item, which may be a bare string or an object."""
    if isinstance(item, str):
        return item
    return str(item.get("question", ""))


def _expected(item: str | dict[str, str]) -> str:
    """The FAQ prompt an in-scope item must retrieve (empty for bare strings)."""
    if isinstance(item, str):
        return ""
    return str(item.get("expected", ""))


def load_eval_set(path: str | Path) -> dict[str, list[dict[str, str] | str]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "in_scope": list(raw.get("in_scope", [])),
        "out_of_scope": list(raw.get("out_of_scope", [])),
    }


def evaluate(
    dataset: faq_core.FaqDataset,
    eval_set: dict[str, list[dict[str, str] | str]],
    *,
    model: Any | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    mode: str = MO_DEFAULT,
    expand: bool = False,
    reranker: Any | None = None,
    confidence: str = "cosine",
) -> EvalReport:
    """Compute recall@1, MRR and a threshold sweep for one dataset.

    With a ``reranker`` the rank search only covers the candidate window the
    reranker actually saw (``RERANK_CANDIDATES``), so an expected FAQ outside
    that window counts as a miss rather than being found in the full corpus.
    """
    embeddings = faq_core.build_embeddings(dataset.embed_texts, model=model, use_cache=False)
    lexical = faq_core.build_lexical_index(dataset.prompts) if mode == "hybrid" else None
    in_scope = eval_set.get("in_scope", [])
    out_of_scope = eval_set.get("out_of_scope", [])
    depth = (
        min(len(dataset.faqs), faq_core.RERANK_CANDIDATES)
        if reranker is not None
        else max(1, len(dataset.faqs))
    )

    hits = 0
    reciprocal_rank = 0.0
    best_scores: list[tuple[float, bool]] = []

    for item in in_scope:
        matches = faq_core.retrieve(
            _question(item),
            dataset.faqs,
            embeddings,
            top_k=depth,
            model=model,
            lexical=lexical,
            mode=mode,
            expand=expand,
            reranker=reranker,
            confidence=confidence,
        )
        expected = _expected(item)
        rank = next(
            (index for index, match in enumerate(matches) if _matches(match.prompt, expected)),
            None,
        )
        if rank == 0:
            hits += 1
        if rank is not None:
            reciprocal_rank += 1.0 / (rank + 1)
        expected_score = matches[rank].score if rank is not None else -1.0
        best_scores.append((expected_score, rank == 0))

    false_scores: list[float] = []
    for item in out_of_scope:
        matches = faq_core.retrieve(
            _question(item),
            dataset.faqs,
            embeddings,
            top_k=1,
            model=model,
            lexical=lexical,
            mode=mode,
            expand=expand,
            reranker=reranker,
            confidence=confidence,
        )
        false_scores.append(matches[0].score if matches else -1.0)

    total = len(in_scope) + len(out_of_scope)
    sweep: list[SweepRow] = []
    for threshold in thresholds:
        answered = sum(1 for score, _ in best_scores if score >= threshold)
        correct = sum(1 for score, is_hit in best_scores if score >= threshold and is_hit)
        false_answers = sum(1 for score in false_scores if score >= threshold)
        correctly_abstained = len(false_scores) - false_answers
        accuracy = (correct + correctly_abstained) / total if total else 0.0
        sweep.append(
            SweepRow(
                threshold=threshold,
                answered_in_scope=answered,
                correct_answers=correct,
                false_answers=false_answers,
                decision_accuracy=round(accuracy, 4),
            )
        )

    return EvalReport(
        in_scope=len(in_scope),
        out_of_scope=len(out_of_scope),
        recall_at_1=round(hits / len(in_scope), 4) if in_scope else 0.0,
        mrr=round(reciprocal_rank / len(in_scope), 4) if in_scope else 0.0,
        sweep=tuple(sweep),
    )


def format_report(report: EvalReport, current: float = faq_core.DEFAULT_THRESHOLD) -> str:
    lines = [
        f"In-scope questions: {report.in_scope}   out-of-scope: {report.out_of_scope}",
        f"recall@1: {report.recall_at_1:.3f}   MRR: {report.mrr:.3f}",
        "",
        "threshold  answered  correct  false_answers  decision_accuracy",
    ]
    for row in report.sweep:
        marker = "  <- current" if abs(row.threshold - current) < 1e-9 else ""
        lines.append(
            f"{row.threshold:9.2f}  {row.answered_in_scope:8d}  {row.correct_answers:7d}  "
            f"{row.false_answers:13d}  {row.decision_accuracy:17.3f}{marker}"
        )
    best = report.best_row()
    if best is not None:
        lines.append("")
        lines.append(
            f"Best decision accuracy at threshold {best.threshold:.2f} "
            f"({best.decision_accuracy:.3f})."
        )
    return "\n".join(lines)


COMPARISON_MODES: tuple[tuple[str, str, bool], ...] = (
    ("embedding", "embedding", False),
    ("embedding+acronyms", "embedding", True),
    ("hybrid+acronyms", "hybrid", True),
)


def compare_modes(
    dataset: faq_core.FaqDataset,
    eval_set: dict[str, list[dict[str, str] | str]],
    *,
    model: Any | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    reranker: Any | None = None,
    confidence: str = "cosine",
) -> list[tuple[str, EvalReport]]:
    """Evaluate each retrieval configuration on the same questions.

    Passing a ``reranker`` adds two more rows: reranking that keeps the cosine
    as confidence (a pure ranking change) and reranking that uses the
    cross-encoder score as confidence (which needs its own threshold).
    """
    results: list[tuple[str, EvalReport]] = []
    for label, mode, expand in COMPARISON_MODES:
        results.append(
            (
                label,
                evaluate(
                    dataset,
                    eval_set,
                    model=model,
                    thresholds=thresholds,
                    mode=mode,
                    expand=expand,
                ),
            )
        )
    if reranker is not None:
        for suffix, confidence_mode in (("rerank", "cosine"), (f"rerank+{confidence}", confidence)):
            results.append(
                (
                    suffix,
                    evaluate(
                        dataset,
                        eval_set,
                        model=model,
                        thresholds=thresholds,
                        reranker=reranker,
                        confidence=confidence_mode,
                    ),
                )
            )
    return results


def format_comparison(
    results: Sequence[tuple[str, EvalReport]], current: float = faq_core.DEFAULT_THRESHOLD
) -> str:
    header = (
        f"{'mode':22} {'recall@1':>9} {'MRR':>6} {'best_thr':>9} {'best_acc':>9} "
        f"{'answered@':>10} {'false@':>7}"
    )
    lines = [header, "-" * len(header)]
    for label, report in results:
        best = report.best_row()
        row = next((r for r in report.sweep if abs(r.threshold - current) < 1e-9), None)
        best_threshold = best.threshold if best else 0.0
        best_accuracy = best.decision_accuracy if best else 0.0
        answered = row.answered_in_scope if row else 0
        wrong = row.false_answers if row else 0
        lines.append(
            f"{label:22} {report.recall_at_1:9.3f} {report.mrr:6.3f} "
            f"{best_threshold:9.2f} {best_accuracy:9.3f} "
            f"{answered:10d} {wrong:7d}"
        )
    lines.append("")
    lines.append(f"answered@/false@ are measured at the current default threshold {current:.2f}.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="faq-eval",
        description="Evaluate retrieval quality and calibrate the confidence threshold.",
    )
    parser.add_argument("--data", default=str(faq_core.default_data_path()), help="FAQ JSON path.")
    parser.add_argument("--eval-set", default=str(DEFAULT_EVAL_SET), help="Golden question set.")
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS),
        help="Thresholds to sweep.",
    )
    parser.add_argument(
        "--mode",
        choices=("embedding", "hybrid"),
        default=MO_DEFAULT,
        help="Retrieval mode to evaluate (default: embedding).",
    )
    parser.add_argument(
        "--expand",
        action="store_true",
        help="Expand campus acronyms in queries before retrieving.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare embedding, embedding+acronyms and hybrid+acronyms side by side.",
    )
    parser.add_argument(
        "--rerank",
        nargs="?",
        const=faq_core.RERANK_MODEL,
        default=None,
        metavar="MODEL",
        help=(
            "Re-score the top candidates with this cross-encoder "
            f"(default: {faq_core.RERANK_MODEL})."
        ),
    )
    parser.add_argument(
        "--confidence",
        choices=faq_core.CONFIDENCE_MODES,
        default="cosine",
        help=(
            "Which score the threshold applies to when reranking: cosine, the "
            "reranker logit ('raw') or its sigmoid."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        dataset = faq_core.load_faqs(args.data)
    except (faq_core.FAQError, OSError) as error:
        print(f"Could not load FAQs: {error}", file=sys.stderr)
        return 1

    try:
        eval_set = load_eval_set(args.eval_set)
    except (OSError, json.JSONDecodeError) as error:
        print(f"Could not load eval set: {error}", file=sys.stderr)
        return 1

    if not eval_set["in_scope"]:
        print("The eval set has no in-scope questions; nothing to measure.", file=sys.stderr)
        return 1

    reranker: Any | None = None
    if args.rerank:
        try:
            reranker = faq_core.load_reranker(args.rerank)
        except (ImportError, OSError, RuntimeError) as error:
            print(
                f"Could not load reranker {args.rerank!r} "
                f"({type(error).__name__}: {error}).",
                file=sys.stderr,
            )
            return 1

    try:
        if args.compare:
            results = compare_modes(
                dataset,
                eval_set,
                thresholds=args.thresholds,
                reranker=reranker,
                confidence=args.confidence,
            )
            print(format_comparison(results))
            return 0
        report = evaluate(
            dataset,
            eval_set,
            thresholds=args.thresholds,
            mode=args.mode,
            expand=args.expand,
            reranker=reranker,
            confidence=args.confidence,
        )
    except (ImportError, OSError, RuntimeError) as error:
        print(
            f"Could not load the embedding model ({type(error).__name__}: {error}). "
            "Install the runtime extras: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
