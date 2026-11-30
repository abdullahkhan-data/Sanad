"""The improvement ladder: add one technique per step, measure every step on the same queries.

Two query sets are used for every step:

* **clean**: the dataset's questions as written (MSA);
* **noisy**: each question rewritten by one perturbation from ``noisy_perturbations`` (Arabizi,
  dialect, typos, ...), assigned round-robin in a seeded shuffle so the mix is balanced.

Each row reports both, plus the change versus the previous step, so every claimed improvement is
backed by a measured difference on identical inputs.
"""

from __future__ import annotations

import random

from sanad.config import LadderConfig
from sanad.data.schema import QADataset
from sanad.pipeline.rag import build_pipeline
from sanad.results import LadderResult, LadderRow
from sanad.robustness.perturb import perturb
from sanad.tracks.common import dedupe_to_parents, metric_depth, per_query_scores, summarize

__all__ = ["noisy_queries", "run_ladder"]


def noisy_queries(
    dataset: QADataset, config: LadderConfig, seed: int
) -> tuple[list[str], list[str]]:
    """Return the noisy query per question and the perturbation name used for each."""
    order = list(range(len(dataset.questions)))
    random.Random(seed).shuffle(order)
    assigned = {
        qi: config.noisy_perturbations[n % len(config.noisy_perturbations)]
        for n, qi in enumerate(order)
    }
    queries, names = [], []
    for i, q in enumerate(dataset.questions):
        p = assigned[i]
        queries.append(perturb(q.text, p, seed=seed, key=q.id))
        names.append(p.name)
    return queries, names


def run_ladder(
    config: LadderConfig, dataset: QADataset, *, seed: int, resamples: int
) -> LadderResult:
    questions = dataset.questions
    depth = metric_depth(config.metrics)
    noisy, _ = noisy_queries(dataset, config, seed)
    clean = [q.text for q in questions]
    rows: list[LadderRow] = []
    for step in config.steps:
        pipeline = build_pipeline(step.pipeline)
        pipeline.index(dataset.passages, step.pipeline.chunker)
        sets = {}
        for label, queries in (("clean", clean), ("noisy", noisy)):
            ranked = dedupe_to_parents(pipeline.retrieve_many(queries, depth * 3), pipeline.parent)
            scores = per_query_scores(questions, [r[:depth] for r in ranked], config.metrics)
            sets[label] = summarize(scores, seed=seed, resamples=resamples)
        delta: dict[str, float] = {}
        if rows:
            prev = rows[-1]
            for label, prev_metrics in (("clean", prev.clean), ("noisy", prev.noisy)):
                for m, est in sets[label].items():
                    delta[f"{label}:{m}"] = round(est.value - prev_metrics[m].value, 6)
        rows.append(
            LadderRow(
                step=step.name,
                description=step.description,
                retriever=pipeline.retriever.name,
                clean=sets["clean"],
                noisy=sets["noisy"],
                delta_vs_previous=delta,
            )
        )
    return LadderResult(
        n_queries=len(questions),
        noisy_mix=[p.name for p in config.noisy_perturbations],
        rows=rows,
    )
