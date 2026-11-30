"""The vector-store interface and the default in-memory implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

__all__ = ["InMemoryVectorStore", "SearchHit", "VectorStore"]

SearchHit = tuple[str, float]


@runtime_checkable
class VectorStore(Protocol):
    """Stores L2-normalized vectors by id; search returns ids by inner product, best first.

    Ties are broken by insertion order so results are deterministic across backends.
    """

    @property
    def name(self) -> str: ...

    def add(self, ids: Sequence[str], vectors: NDArray[np.float32]) -> None: ...

    def search(self, queries: NDArray[np.float32], k: int) -> list[list[SearchHit]]: ...

    def __len__(self) -> int: ...


def _check(ids: Sequence[str], vectors: NDArray[np.float32]) -> None:
    if vectors.ndim != 2 or len(ids) != vectors.shape[0]:
        raise ValueError(f"expected {len(ids)} vectors as a 2-D array, got shape {vectors.shape}")


class InMemoryVectorStore:
    """Exact search with one matrix multiply. Fine for up to roughly a million vectors."""

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._chunks: list[NDArray[np.float32]] = []
        self._matrix: NDArray[np.float32] | None = None

    @property
    def name(self) -> str:
        return "memory"

    def add(self, ids: Sequence[str], vectors: NDArray[np.float32]) -> None:
        _check(ids, vectors)
        self._ids.extend(ids)
        self._chunks.append(np.asarray(vectors, dtype=np.float32))
        self._matrix = None

    def _all(self) -> NDArray[np.float32]:
        if self._matrix is None:
            self._matrix = np.vstack(self._chunks) if self._chunks else np.zeros((0, 0), np.float32)
        return self._matrix

    def search(self, queries: NDArray[np.float32], k: int) -> list[list[SearchHit]]:
        matrix = self._all()
        if matrix.shape[0] == 0:
            return [[] for _ in range(len(queries))]
        scores = np.asarray(queries, dtype=np.float32) @ matrix.T
        k = min(k, matrix.shape[0])
        results: list[list[SearchHit]] = []
        for row in scores:
            order = np.argsort(-row, kind="stable")[:k]
            results.append([(self._ids[i], float(row[i])) for i in order])
        return results

    def __len__(self) -> int:
        return len(self._ids)
