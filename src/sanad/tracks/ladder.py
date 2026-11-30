"""The improvement ladder: add one technique per step, measure every step on the same queries.

Two query sets are used for every step:

* **clean**: the dataset's questions as written (MSA);
* **noisy**: each question rewritten by one perturbation from ``noisy_perturbations`` (Arabizi,
  dialect, typos, ...), assigned round-robin in a seeded shuffle so the mix is balanced;
* **independent Arabizi** (optional): hand-written Arabizi rewrites of the questions. The
  ``arabizi`` perturbation is produced by forward rules that the query normalizer inverts, so its
  gain is a round-trip upper bound; this set was written without those rules and measures the
  normalizer without that bias.

Each row reports both, plus the change versus the previous step, so every claimed improvement is
backed by a measured difference on identical inputs.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from sanad.config import LadderConfig
from sanad.data.schema import QADataset
from sanad.pipeline.rag import build_pipeline
from sanad.results import LadderResult, LadderRow
from sanad.robustness.perturb import perturb
from sanad.tracks.common import dedupe_to_parents, metric_depth, per_query_scores, summarize

__all__ = ["load_rewrites", "noisy_queries", "run_ladder"]


def load_rewrites(path: str | Path) -> dict[str, str]:
    """``question id -> rewritten query`` from a JSONL file with ``id`` and ``arabizi`` fields."""
    rows = (json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines())
    return {str(r["id"]): str(r["arabizi"]) for r in rows if r}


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
    questions = list(dataset.questions)
    depth = metric_depth(config.metrics)
    noisy, _ = noisy_queries(dataset, config, seed)
    clean = [q.text for q in questions]
    query_sets = {"clean": (questions, clean), "noisy": (questions, noisy)}
    n_independent = None
    if config.independent_arabizi is not None:
        rewrites = load_rewrites(config.independent_arabizi)
        subset = [q for q in questions if q.id in rewrites]
        if not subset:
            raise ValueError(f"no question ids of {dataset.name} in {config.independent_arabizi}")
        query_sets["independent_arabizi"] = (subset, [rewrites[q.id] for q in subset])
        n_independent = len(subset)
    rows: list[LadderRow] = []
    for step in config.steps:
        pipeline = build_pipeline(step.pipeline)
        pipeline.index(dataset.passages, step.pipeline.chunker)
        sets = {}
        for label, (qs, queries) in query_sets.items():
            ranked = dedupe_to_parents(pipeline.retrieve_many(queries, depth * 3), pipeline.parent)
            scores = per_query_scores(qs, [r[:depth] for r in ranked], config.metrics)
            sets[label] = summarize(scores, seed=seed, resamples=resamples)
        delta: dict[str, float] = {}
        if rows:
            prev = rows[-1]
            previous = {
                "clean": prev.clean,
                "noisy": prev.noisy,
                "independent_arabizi": prev.independent_arabizi or {},
            }
            for label, metrics in sets.items():
                for m, est in metrics.items():
                    if m in previous[label]:
                        delta[f"{label}:{m}"] = round(est.value - previous[label][m].value, 6)
        rows.append(
            LadderRow(
                step=step.name,
                description=step.description,
                retriever=pipeline.retriever.name,
                clean=sets["clean"],
                noisy=sets["noisy"],
                independent_arabizi=sets.get("independent_arabizi"),
                delta_vs_previous=delta,
            )
        )
    return LadderResult(
        n_queries=len(questions),
        noisy_mix=[p.name for p in config.noisy_perturbations],
        rows=rows,
        n_independent_arabizi=n_independent,
    )
