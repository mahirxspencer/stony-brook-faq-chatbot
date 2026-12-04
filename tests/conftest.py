"""Shared fixtures.

The embedding model is the only external network/hardware boundary in this
project, so tests replace it with :class:`FakeEmbedder`: deterministic hashing
bag-of-words vectors with the same normalized float32 shape the real model
returns. Nothing here touches the network, torch, or the real model cache.
"""

from __future__ import annotations

import json
import re
import sys
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeEmbedder:
    """Deterministic stand-in for SentenceTransformer."""

    dim = 256

    def __init__(self) -> None:
        self.calls = 0

    def encode(
        self,
        texts: Sequence[str],
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
        batch_size: int = 32,
    ) -> np.ndarray:
        self.calls += 1
        vectors = np.array([self._vector(text) for text in texts], dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors = vectors / norms
        return vectors

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9]+", str(text).lower())
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        for feature in features:
            vector[zlib.crc32(feature.encode("utf-8")) % self.dim] += 1.0
        return vector


SAMPLE_FAQS: list[dict[str, Any]] = [
    {
        "prompt": "How can I submit a Stony Brook University application?",
        "answer": "All applications must be completed online. Review the required documents first.",
        "urls": ["https://www.stonybrook.edu/commcms/spd/admissions/faq.php"],
        "source_url": "https://www.stonybrook.edu/commcms/spd/admissions/faq.php",
    },
    {
        "prompt": "Where can I find graduate business program FAQs?",
        "answer": "Graduate business program FAQs are on the College of Business website.",
        "urls": ["https://www.stonybrook.edu/commcms/business/graduates/faqs"],
        "source_url": "https://www.stonybrook.edu/commcms/business/graduates/faqs",
    },
]


@pytest.fixture
def fake_model() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def write_faqs(tmp_path: Path) -> Callable[..., Path]:
    """Write raw FAQ objects to a JSON file and return its path."""

    def _write(entries: Any, name: str = "faqs.json") -> Path:
        path = tmp_path / name
        payload = entries if isinstance(entries, str) else json.dumps(entries)
        path.write_text(payload, encoding="utf-8")
        return path

    return _write
