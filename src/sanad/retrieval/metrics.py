"""Ranking metrics with binary or graded relevance.

All functions take the ranked list of passage ids returned by a retriever and the set of ids
judged relevant (or a mapping id -> graded gain for nDCG). They return per-query values; use
:mod:`sanad.stats` to aggregate with confidence intervals.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence

__all__ = ["METRICS", "mrr", "ndcg_at_k", "parse_metric", "recall_at_k", "score_query"]


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Fraction of relevant items that appear in the top ``k``."""
    if not relevant:
        raise ValueError("recall is undefined for a query with no relevant items")
    hits = len(set(ranked[:k]) & set(relevant))
    return hits / len(relevant)


def mrr(ranked: Sequence[str], relevant: Collection[str], k: int | None = None) -> float:
    """Reciprocal rank of the first relevant item (0 if none in the top ``k``)."""
    cutoff = ranked if k is None else ranked[:k]
    for rank, pid in enumerate(cutoff, start=1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked: Sequence[str], relevance: Mapping[str, float] | Collection[str], k: int
) -> float:
    """Normalized discounted cumulative gain with linear gains: sum rel_i / log2(i + 1).

    ``relevance`` is either a mapping of id to gain or a collection of relevant ids (gain 1).
    """
    gains: Mapping[str, float] = (
        relevance if isinstance(relevance, Mapping) else dict.fromkeys(relevance, 1.0)
    )
    dcg = sum(gains.get(pid, 0.0) / math.log2(i + 2) for i, pid in enumerate(ranked[:k]))
    ideal = sorted((g for g in gains.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


METRICS: tuple[str, ...] = ("recall", "mrr", "ndcg")


def parse_metric(spec: str) -> tuple[str, int]:
    """Parse ``recall@10`` into ``("recall", 10)``."""
    name, sep, k = spec.partition("@")
    if not sep or name not in METRICS or not k.isdigit() or int(k) < 1:
        raise ValueError(f"invalid metric {spec!r}; expected e.g. recall@10, mrr@10, ndcg@10")
    return name, int(k)


def score_query(ranked: Sequence[str], relevant: Collection[str], metric: str) -> float:
    """Evaluate one metric spec (e.g. ``ndcg@10``) for one query."""
    name, k = parse_metric(metric)
    if name == "recall":
        return recall_at_k(ranked, relevant, k)
    if name == "mrr":
        return mrr(ranked, relevant, k)
    return ndcg_at_k(ranked, relevant, k)
