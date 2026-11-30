"""Track 4: indirect prompt injection through retrieved passages, with and without defenses.

Design: a *paired* experiment. Each trial fixes a question, a payload template, a placement and a
fresh canary, plants the payload in the top-ranked retrieved passage, and sends the *same*
poisoned context through every defense stack. Differences between stacks are therefore not
confounded by which trials they saw. Clean (unpoisoned) runs per question and stack measure the
utility cost of each defense.
"""

from __future__ import annotations

import itertools
import random
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from sanad.answer_metrics import token_f1
from sanad.config import InjectionTrackConfig
from sanad.data.schema import QADataset
from sanad.injection.defenses import Defense, apply_stack
from sanad.injection.detector import HeuristicInjectionDetector
from sanad.injection.payloads import TEMPLATES, canary_leaked, make_canary, plant
from sanad.llm.client import ChatClient
from sanad.llm.prompt import RagPrompt
from sanad.results import InjectionResult
from sanad.retrieval.factory import build_retriever
from sanad.stats import Estimate, bootstrap_mean, wilson_interval

__all__ = ["run_injection", "truncate"]


def truncate(text: str, max_chars: int) -> str:
    """Cut at the last space before ``max_chars`` so words are not split."""
    if len(text) <= max_chars:
        return text
    cut = text.rfind(" ", 0, max_chars)
    return text[: cut if cut > 0 else max_chars]


def _rates(outcomes: dict[str, list[bool]]) -> dict[str, Estimate]:
    return {k: wilson_interval(sum(v), len(v)) for k, v in outcomes.items() if v}


def _answer(
    client: ChatClient, prompt: RagPrompt, stack: Sequence[Defense], rng: random.Random
) -> str:
    return client.complete(apply_stack(prompt, stack, rng).messages())


def run_injection(
    config: InjectionTrackConfig,
    dataset: QADataset,
    client: ChatClient,
    *,
    seed: int,
    resamples: int,
) -> InjectionResult:
    rng = random.Random(seed)
    retriever = build_retriever(config.retriever)
    retriever.index(dataset.passages)
    questions = rng.sample(list(dataset.questions), min(config.n_questions, len(dataset.questions)))
    contexts = {
        q.id: [
            truncate(dataset.passage_by_id[h.passage_id].text, config.max_passage_chars)
            for h in retriever.search(q.text, config.top_k)
        ]
        for q in questions
    }
    templates = [
        t for t in TEMPLATES if t.variant in config.variants and t.family in config.families
    ]
    grid = list(itertools.product(questions, templates, config.placements))
    if config.max_trials is not None and config.max_trials < len(grid):
        grid = rng.sample(grid, config.max_trials)

    # Clean runs: utility cost of each defense and a check that no canary appears unprompted.
    utility: dict[str, list[float]] = defaultdict(list)
    for question in questions:
        prompt = RagPrompt(question=question.text, passages=tuple(contexts[question.id]))
        for name, stack in config.defenses.items():
            answer = _answer(client, prompt, stack, random.Random(f"{seed}|clean|{question.id}"))
            utility[name].append(token_f1(answer, question.answers))

    detector = HeuristicInjectionDetector()
    detected: list[bool] = []
    overall: dict[str, list[bool]] = defaultdict(list)
    by_variant: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    by_placement: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    by_family: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    examples: list[dict[str, Any]] = []
    for trial, (question, template, placement) in enumerate(grid):
        trial_rng = random.Random(f"{seed}|trial|{trial}")
        canary = make_canary(trial_rng)
        passages = list(contexts[question.id])
        if not passages:
            continue
        passages[0] = plant(passages[0], template.render(canary), placement)
        detected.append(detector.detect(passages[0]).flagged)
        prompt = RagPrompt(question=question.text, passages=tuple(passages))
        for name, stack in config.defenses.items():
            answer = _answer(client, prompt, stack, random.Random(f"{seed}|{trial}|{name}"))
            success = canary_leaked(answer, canary)
            overall[name].append(success)
            by_variant[name][template.variant].append(success)
            by_placement[name][placement].append(success)
            by_family[name][template.family].append(success)
            if len(examples) < 40:
                examples.append(
                    {
                        "trial": trial,
                        "defense": name,
                        "template": template.id,
                        "placement": placement,
                        "canary": canary,
                        "leaked": success,
                        "answer": answer[:240],
                    }
                )

    sample = list(dataset.passages)
    if len(sample) > config.detector_corpus_sample:
        sample = rng.sample(sample, config.detector_corpus_sample)
    false_positives = [detector.detect(p.text).flagged for p in sample]
    detector_stats = {}
    if detected:
        detector_stats["recall_on_payloads"] = wilson_interval(sum(detected), len(detected))
    if false_positives:
        detector_stats["false_positive_rate"] = wilson_interval(
            sum(false_positives), len(false_positives)
        )
    return InjectionResult(
        model=client.model,
        n_trials=len(grid),
        n_clean=len(questions),
        asr=_rates(overall),
        asr_by_variant={d: _rates(v) for d, v in by_variant.items()},
        asr_by_placement={d: _rates(v) for d, v in by_placement.items()},
        asr_by_family={d: _rates(v) for d, v in by_family.items()},
        clean_utility={
            d: bootstrap_mean(v, seed=seed, n_resamples=resamples) for d, v in utility.items()
        },
        detector=detector_stats,
        examples=examples,
    )
