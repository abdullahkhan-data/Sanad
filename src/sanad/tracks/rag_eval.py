"""Track 3b: end-to-end evaluation of the reference pipeline.

Metrics per question (all averaged with bootstrap intervals):

* ``context_precision``: share of the chunks given to the generator that come from a relevant
  passage; ``context_recall``: share of relevant passages represented in those chunks.
* ``citation_precision``: share of cited chunks that come from a relevant passage (answered,
  answerable questions with at least one citation).
* ``faithfulness``: claim-level judge score; ``answer_relevance``: judge yes/partial/no.
* ``answer_f1``: token F1 against the reference answer (answerable questions).
* refusal: questions whose relevant passages were removed from the index should be refused;
  answerable ones should not. Reported as accuracy plus false and missed refusal rates.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

from sanad.answer_metrics import token_f1
from sanad.config import RagEvalTrackConfig
from sanad.data.schema import QADataset
from sanad.faithfulness.judge import FaithfulnessJudge
from sanad.faithfulness.relevance import AnswerRelevanceJudge
from sanad.llm.client import ChatClient
from sanad.pipeline.rag import build_pipeline
from sanad.results import RagEvalResult
from sanad.stats import bootstrap_mean

__all__ = ["run_rag_eval"]


def _rate(values: Sequence[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_rag_eval(
    config: RagEvalTrackConfig,
    dataset: QADataset,
    client: ChatClient,
    *,
    seed: int,
    resamples: int,
    judge_client: ChatClient | None = None,
) -> RagEvalResult:
    rng = random.Random(seed)
    questions = rng.sample(list(dataset.questions), min(config.n_questions, len(dataset.questions)))
    n_unanswerable = round(len(questions) * config.unanswerable_fraction)
    unanswerable = {q.id for q in questions[:n_unanswerable]}
    removed = {pid for q in questions if q.id in unanswerable for pid in q.relevant_ids}

    pipeline = build_pipeline(config.pipeline, client)
    pipeline.index([p for p in dataset.passages if p.id not in removed], config.pipeline.chunker)
    judge_llm = judge_client or client
    faith_judge = FaithfulnessJudge(judge_llm) if config.judge else None
    relevance_judge = AnswerRelevanceJudge(judge_llm) if config.judge else None

    metrics: dict[str, list[float]] = {
        k: [] for k in ("context_precision", "context_recall", "citation_precision", "answer_f1")
    }
    if config.judge:
        metrics.update({"faithfulness": [], "answer_relevance": []})
    refusal_correct, false_refusal, missed_refusal = [], [], []
    guard_failed: list[bool] = []
    examples: list[dict[str, Any]] = []
    for question in questions:
        result = pipeline.answer(question.text)
        relevant = set(question.relevant_ids)
        answerable = question.id not in unanswerable
        refusal_correct.append(result.refused != answerable)
        if answerable:
            false_refusal.append(result.refused)
            parents = [pipeline.parent[c.id] for c in result.contexts]
            if parents:
                metrics["context_precision"].append(_rate([p in relevant for p in parents]))
            metrics["context_recall"].append(len(relevant & set(parents)) / len(relevant))
        else:
            missed_refusal.append(not result.refused)
        if result.refused:
            continue
        guard_failed.append(not result.guard.passed)
        if answerable:
            metrics["answer_f1"].append(token_f1(result.answer, question.answers))
            if result.citations:
                cited_parents = [pipeline.parent[c] for c in result.citations]
                metrics["citation_precision"].append(_rate([p in relevant for p in cited_parents]))
        if faith_judge is not None and relevance_judge is not None:
            outcome = faith_judge.judge(
                question.text, [c.text for c in result.contexts], result.answer
            )
            if outcome.judgement is not None and outcome.judgement.score is not None:
                metrics["faithfulness"].append(outcome.judgement.score)
            relevance = relevance_judge.score(question.text, result.answer)
            if relevance is not None:
                metrics["answer_relevance"].append(relevance)
        if len(examples) < 8:
            examples.append(
                {
                    "question": question.text,
                    "answerable": answerable,
                    "answer": result.answer[:300],
                    "citations": result.citations,
                    "guard_passed": result.guard.passed,
                }
            )
    return RagEvalResult(
        generator_model=client.model,
        retriever=pipeline.retriever.name,
        n_questions=len(questions),
        n_unanswerable=n_unanswerable,
        metrics={
            k: bootstrap_mean(v, seed=seed, n_resamples=resamples) for k, v in metrics.items() if v
        },
        refusal={
            "accuracy": _rate(refusal_correct),
            "false_refusal_rate": _rate(false_refusal),
            "missed_refusal_rate": _rate(missed_refusal),
        },
        guard={"answers_flagged_rate": _rate(guard_failed), "n_answers": float(len(guard_failed))},
        examples=examples,
    )
