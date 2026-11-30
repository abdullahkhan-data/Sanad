"""Dense retrieval with a sentence-transformers bi-encoder (requires the ``[dense]`` extra).

Defaults to ``intfloat/multilingual-e5-small``, which expects ``query: `` / ``passage: ``
prefixes. Embeddings are L2-normalized, so the inner product is cosine similarity.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from sanad.data.schema import Passage
from sanad.retrieval.base import ScoredPassage

__all__ = ["DenseConfig", "DenseRetriever"]


class DenseConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str = "intfloat/multilingual-e5-small"
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    batch_size: int = 32
    device: str = "cpu"
    max_seq_length: int | None = 512


class DenseRetriever:
    def __init__(self, config: DenseConfig | None = None) -> None:
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Dense retrieval needs optional dependencies: pip install 'sanad[dense]'"
            ) from exc
        self.config = config or DenseConfig()
        self._np = np
        self._model: Any = SentenceTransformer(self.config.model_name, device=self.config.device)
        if self.config.max_seq_length is not None:
            self._model.max_seq_length = self.config.max_seq_length
        self._ids: list[str] = []
        self._matrix: Any = None

    @property
    def name(self) -> str:
        return f"dense:{self.config.model_name.rsplit('/', 1)[-1]}"

    def _encode(self, texts: Sequence[str]) -> Any:
        return self._model.encode(
            list(texts),
            batch_size=self.config.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def index(self, passages: Sequence[Passage]) -> None:
        self._ids = [p.id for p in passages]
        self._matrix = self._encode([self.config.passage_prefix + p.text for p in passages])

    def search(self, query: str, k: int) -> list[ScoredPassage]:
        return self.search_many([query], k)[0]

    def search_many(self, queries: Sequence[str], k: int) -> list[list[ScoredPassage]]:
        if self._matrix is None:
            raise RuntimeError("DenseRetriever.search called before index()")
        np = self._np
        q = self._encode([self.config.query_prefix + text for text in queries])
        scores = q @ self._matrix.T
        k = min(k, len(self._ids))
        results: list[list[ScoredPassage]] = []
        for row in scores:
            # Stable sort on negated scores keeps corpus order for ties.
            order = np.argsort(-row, kind="stable")[:k]
            results.append([ScoredPassage(self._ids[i], float(row[i])) for i in order])
        return results
