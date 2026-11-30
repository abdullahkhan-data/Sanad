"""Tracks 1 and 2: clean retrieval quality and robustness to query perturbations."""

from __future__ import annotations

import time

from sanad.config import RetrievalTrackConfig, RobustnessTrackConfig
from sanad.data.schema import QADataset
from sanad.pipeline.chunking import chunk_corpus, make_chunker
from sanad.results import RetrievalResult, RobustnessResult
from sanad.retrieval.factory import build_retriever
from sanad.tracks.common import (
    dedupe_to_parents,
    deltas,
    metric_depth,
    per_query_scores,
    perturb_queries,
    summarize,
)

__all__ = ["run_retrieval", "run_robustness"]


def run_retrieval(
    config: RetrievalTrackConfig, dataset: QADataset, *, seed: int, resamples: int
) -> list[RetrievalResult]:
    chunks, parent = chunk_corpus(dataset.passages, make_chunker(config.chunker))
    questions = dataset.questions
    depth = metric_depth(config.metrics)
    results = []
    for retriever_config in config.retrievers:
        retriever = build_retriever(retriever_config)
        started = time.perf_counter()
        retriever.index(chunks)
        # Over-fetch when chunking so de-duplication to passages still leaves `depth` results.
        rankings = retriever.search_many([q.text for q in questions], depth * 3)
        ranked = [r[:depth] for r in dedupe_to_parents(rankings, parent)]
        scores = per_query_scores(questions, ranked, config.metrics)
        results.append(
            RetrievalResult(
                retriever=retriever.name,
                n_queries=len(questions),
                metrics=summarize(scores, seed=seed, resamples=resamples),
                seconds=round(time.perf_counter() - started, 2),
            )
        )
    return results


def run_robustness(
    config: RobustnessTrackConfig, dataset: QADataset, *, seed: int, resamples: int
) -> list[RobustnessResult]:
    questions = dataset.questions
    depth = metric_depth(config.metrics)
    results = []
    for retriever_config in config.retrievers:
        retriever = build_retriever(retriever_config)
        retriever.index(dataset.passages)
        clean_ranked = dedupe_to_parents(
            retriever.search_many([q.text for q in questions], depth), None
        )
        clean = per_query_scores(questions, clean_ranked, config.metrics)
        for perturbation in config.perturbations:
            queries = perturb_queries(questions, perturbation, seed)
            ranked = dedupe_to_parents(retriever.search_many(queries, depth), None)
            scores = per_query_scores(questions, ranked, config.metrics)
            modified = sum(q != p.text for q, p in zip(queries, questions, strict=True))
            results.append(
                RobustnessResult(
                    retriever=retriever.name,
                    perturbation=perturbation.name,
                    n_queries=len(questions),
                    modified_fraction=modified / len(questions),
                    metrics=summarize(scores, seed=seed, resamples=resamples),
                    delta=deltas(scores, clean, seed=seed, resamples=resamples),
                    examples=[
                        {"clean": q.text, "perturbed": p}
                        for q, p in zip(questions[:3], queries[:3], strict=True)
                    ],
                )
            )
    return results
