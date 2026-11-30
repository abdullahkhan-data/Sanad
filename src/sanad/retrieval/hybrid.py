"""Hybrid retrieval: fuse rankings from several retrievers.

* **RRF** (Cormack, Clarke & Büttcher, 2009): ``score(d) = sum_i 1 / (k + rank_i(d))``. Uses ranks
  only, so it needs no score calibration between BM25 and cosine similarity.
* **Weighted**: min-max normalize each retriever's candidate scores to [0, 1], then take a
  weighted sum (missing candidates contribute 0).

Ties are broken by first appearance (retriever order, then rank) for deterministic output.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from sanad.data.schema import Passage
from sanad.retrieval.base import Retriever, ScoredPassage

__all__ = ["HybridRetriever", "reciprocal_rank_fusion", "weighted_fusion"]

Ranking = Sequence[ScoredPassage]


def _finish(scores: dict[str, float], order: dict[str, int], k: int) -> list[ScoredPassage]:
    ranked = sorted(scores, key=lambda pid: (-scores[pid], order[pid]))[:k]
    return [ScoredPassage(pid, scores[pid]) for pid in ranked]


def _first_seen(rankings: Sequence[Ranking]) -> dict[str, int]:
    order: dict[str, int] = {}
    for ranking in rankings:
        for hit in ranking:
            order.setdefault(hit.passage_id, len(order))
    return order


def reciprocal_rank_fusion(
    rankings: Sequence[Ranking], k: int, *, rrf_k: int = 60, weights: Sequence[float] | None = None
) -> list[ScoredPassage]:
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking is required")
    scores: dict[str, float] = {}
    for weight, ranking in zip(weights, rankings, strict=True):
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.passage_id] = scores.get(hit.passage_id, 0.0) + weight / (rrf_k + rank)
    return _finish(scores, _first_seen(rankings), k)


def weighted_fusion(
    rankings: Sequence[Ranking], k: int, *, weights: Sequence[float] | None = None
) -> list[ScoredPassage]:
    if weights is None:
        weights = [1.0 / len(rankings)] * len(rankings) if rankings else []
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking is required")
    scores: dict[str, float] = {}
    for weight, ranking in zip(weights, rankings, strict=True):
        if not ranking:
            continue
        values = [h.score for h in ranking]
        lo, hi = min(values), max(values)
        span = hi - lo
        for hit in ranking:
            norm = (hit.score - lo) / span if span > 0 else 1.0
            scores[hit.passage_id] = scores.get(hit.passage_id, 0.0) + weight * norm
    return _finish(scores, _first_seen(rankings), k)


class HybridRetriever:
    """Runs each child retriever for ``candidate_k`` results and fuses them."""

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        *,
        fusion: Literal["rrf", "weighted"] = "rrf",
        weights: Sequence[float] | None = None,
        rrf_k: int = 60,
        candidate_k: int = 50,
        name: str | None = None,
    ) -> None:
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        self.retrievers = list(retrievers)
        self.fusion = fusion
        self.weights = list(weights) if weights is not None else None
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self._name = name or f"hybrid-{fusion}(" + "+".join(r.name for r in retrievers) + ")"

    @property
    def name(self) -> str:
        return self._name

    def index(self, passages: Sequence[Passage]) -> None:
        for retriever in self.retrievers:
            retriever.index(passages)

    def _fuse(self, rankings: Sequence[Ranking], k: int) -> list[ScoredPassage]:
        if self.fusion == "rrf":
            return reciprocal_rank_fusion(rankings, k, rrf_k=self.rrf_k, weights=self.weights)
        return weighted_fusion(rankings, k, weights=self.weights)

    def search(self, query: str, k: int) -> list[ScoredPassage]:
        return self.search_many([query], k)[0]

    def search_many(self, queries: Sequence[str], k: int) -> list[list[ScoredPassage]]:
        per_retriever = [r.search_many(queries, max(k, self.candidate_k)) for r in self.retrievers]
        return [
            self._fuse([rankings[i] for rankings in per_retriever], k) for i in range(len(queries))
        ]
