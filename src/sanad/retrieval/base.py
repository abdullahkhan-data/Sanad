"""The retriever interface shared by lexical and dense implementations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from sanad.data.schema import Passage

__all__ = ["Retriever", "ScoredPassage"]


@dataclass(frozen=True, slots=True)
class ScoredPassage:
    passage_id: str
    score: float


@runtime_checkable
class Retriever(Protocol):
    """Index a passage collection once, then answer ranked top-k queries.

    Implementations must be deterministic: equal scores are broken by corpus order, so two runs
    with the same inputs return identical rankings.
    """

    @property
    def name(self) -> str:
        """Identifier used in result files, e.g. ``bm25`` or ``dense:multilingual-e5-small``."""
        ...

    def index(self, passages: Sequence[Passage]) -> None: ...

    def search(self, query: str, k: int) -> list[ScoredPassage]: ...

    def search_many(self, queries: Sequence[str], k: int) -> list[list[ScoredPassage]]:
        """Batched search. Dense retrievers override this to encode queries in batches."""
        ...
