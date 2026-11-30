"""Helpers shared by the retrieval-based tracks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sanad.data.schema import Question
from sanad.retrieval.base import ScoredPassage
from sanad.retrieval.metrics import parse_metric, score_query
from sanad.robustness.perturb import Perturbation, perturb
from sanad.stats import Estimate, bootstrap_mean, paired_bootstrap_delta

__all__ = ["dedupe_to_parents", "metric_depth", "per_query_scores", "perturb_queries", "summarize"]


def metric_depth(metrics: Sequence[str]) -> int:
    """How many results are needed to compute every metric."""
    return max(parse_metric(m)[1] for m in metrics)


def dedupe_to_parents(
    rankings: Sequence[Sequence[ScoredPassage]], parent: Mapping[str, str] | None
) -> list[list[str]]:
    """Map chunk ids to source passage ids, keeping the first (best) occurrence of each."""
    out: list[list[str]] = []
    for ranking in rankings:
        seen: dict[str, None] = {}
        for hit in ranking:
            seen.setdefault(
                parent.get(hit.passage_id, hit.passage_id) if parent else hit.passage_id
            )
        out.append(list(seen))
    return out


def per_query_scores(
    questions: Sequence[Question], ranked_ids: Sequence[Sequence[str]], metrics: Sequence[str]
) -> dict[str, list[float]]:
    return {
        m: [score_query(r, q.relevant_ids, m) for q, r in zip(questions, ranked_ids, strict=True)]
        for m in metrics
    }


def summarize(
    scores: Mapping[str, Sequence[float]], *, seed: int, resamples: int
) -> dict[str, Estimate]:
    return {m: bootstrap_mean(v, seed=seed, n_resamples=resamples) for m, v in scores.items()}


def deltas(
    treated: Mapping[str, Sequence[float]],
    control: Mapping[str, Sequence[float]],
    *,
    seed: int,
    resamples: int,
) -> dict[str, Estimate]:
    return {
        m: paired_bootstrap_delta(treated[m], control[m], seed=seed, n_resamples=resamples)
        for m in treated
    }


def perturb_queries(
    questions: Sequence[Question], perturbation: Perturbation, seed: int
) -> list[str]:
    return [perturb(q.text, perturbation, seed=seed, key=q.id) for q in questions]
