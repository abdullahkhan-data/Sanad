"""Track 3a: judge calibration. How far can the LLM judge's faithfulness labels be trusted?"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from sanad.config import FaithfulnessTrackConfig
from sanad.data.schema import QADataset
from sanad.faithfulness.calibration import (
    LabeledExample,
    agreement,
    build_construction_set,
    load_labels,
)
from sanad.faithfulness.judge import FaithfulnessJudge
from sanad.llm.client import ChatClient
from sanad.results import FaithfulnessResult

__all__ = ["run_faithfulness"]


def run_faithfulness(
    config: FaithfulnessTrackConfig, dataset: QADataset, client: ChatClient, *, seed: int
) -> FaithfulnessResult:
    sources: dict[str, list[LabeledExample]] = {}
    if config.n_construction:
        sources["construction"] = build_construction_set(dataset, config.n_construction, seed=seed)
    if config.labels_file is not None:
        sources["human"] = load_labels(config.labels_file)
    if not sources:
        raise ValueError("faithfulness track needs n_construction > 0 or a labels_file")

    judge = FaithfulnessJudge(client)
    by_source = {}
    kind_hits: defaultdict[str, list[bool]] = defaultdict(list)
    failures = 0
    examples: list[dict[str, Any]] = []
    total = 0
    for source, items in sources.items():
        reference, predicted = [], []
        for item in items:
            total += 1
            outcome = judge.judge(item.question, item.context, item.answer)
            label = outcome.judgement.label if outcome.judgement else None
            if label is None:
                failures += 1  # unparseable or claim-free: excluded from agreement, counted here
            else:
                reference.append(item.label)
                predicted.append(label)
                kind_hits[item.kind].append(label == item.label)
            if len(examples) < 12:
                examples.append(
                    {
                        "id": item.id,
                        "kind": item.kind,
                        "answer": item.answer[:200],
                        "reference": item.label,
                        "judge": label,
                        "score": outcome.judgement.score if outcome.judgement else None,
                    }
                )
        if reference:
            by_source[source] = agreement(reference, predicted)
    return FaithfulnessResult(
        judge_model=client.model,
        n_examples=total,
        parse_failures=failures,
        by_source=by_source,
        by_kind={
            kind: {"accuracy": sum(hits) / len(hits), "n": float(len(hits))}
            for kind, hits in sorted(kind_hits.items())
        },
        examples=examples,
    )
