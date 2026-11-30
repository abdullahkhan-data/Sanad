"""Judge calibration: compare judge labels with reference labels.

Two sources of reference labels are supported:

* **Human labels** from a JSONL file (one :class:`LabeledExample` per line). This is the real
  test of judge validity and what the project asks contributors to provide.
* **Construction labels** built automatically from an extractive QA dataset: the gold answer
  span is faithful to its own passage by construction, and two kinds of unfaithful answers are
  made from it. These labels are cheap and objective but are *not* human judgements, and the
  negatives are easier than real hallucinations; results are reported under that name.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from sanad.data.schema import QADataset
from sanad.stats import cohen_kappa

__all__ = [
    "AgreementReport",
    "LabeledExample",
    "agreement",
    "build_construction_set",
    "load_labels",
]

Label = Literal["faithful", "unfaithful"]
ExampleKind = Literal["gold_span", "swapped_answer", "number_swap", "human"]
_NUMBER_RE = re.compile(r"\d+")


class LabeledExample(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    context: str
    answer: str
    label: Label
    kind: ExampleKind = "human"


class AgreementReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    n: int
    accuracy: float
    kappa: float
    confusion: dict[str, dict[str, int]]
    """``confusion[reference][judge]`` counts."""


def agreement(reference: Sequence[str], judge: Sequence[str]) -> AgreementReport:
    """Accuracy, Cohen's kappa and a confusion matrix between two label sequences."""
    if len(reference) != len(judge):
        raise ValueError("label sequences must have equal length")
    if not reference:
        raise ValueError("no labelled items to compare")
    pairs = Counter(zip(reference, judge, strict=True))
    labels = sorted(set(reference) | set(judge))
    confusion = {r: {j: pairs.get((r, j), 0) for j in labels} for r in labels}
    accuracy = sum(r == j for r, j in zip(reference, judge, strict=True)) / len(reference)
    return AgreementReport(
        n=len(reference),
        accuracy=accuracy,
        kappa=cohen_kappa(reference, judge),
        confusion=confusion,
    )


def load_labels(path: str | Path) -> list[LabeledExample]:
    """Read human-labelled examples from a JSONL file (blank lines ignored)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [LabeledExample.model_validate_json(line) for line in lines if line.strip()]


def _bump_number(answer: str, rng: random.Random) -> str | None:
    matches = list(_NUMBER_RE.finditer(answer))
    if not matches:
        return None
    m = rng.choice(matches)
    value = int(m.group())
    new = value + rng.choice((-3, -2, -1, 1, 2, 3)) if value > 3 else value + rng.randint(1, 3)
    return answer[: m.start()] + str(new) + answer[m.end() :]


def build_construction_set(dataset: QADataset, n: int, *, seed: int) -> list[LabeledExample]:
    """Make ``n`` faithful and up to ``n`` unfaithful examples from gold answer spans.

    For each sampled question the gold span against its own passage is labelled faithful. The
    matching negative changes a number in the span when it has one (a subtle, plausible error)
    and otherwise uses another question's gold answer (an off-topic, easy error).
    """
    rng = random.Random(seed)
    pool = [q for q in dataset.questions if q.answers]
    chosen = rng.sample(pool, min(n, len(pool)))
    examples: list[LabeledExample] = []
    for i, question in enumerate(chosen):
        context = dataset.passage_by_id[question.relevant_ids[0]].text
        answer = question.answers[0]
        examples.append(
            LabeledExample(
                id=f"{question.id}:gold",
                question=question.text,
                context=context,
                answer=answer,
                label="faithful",
                kind="gold_span",
            )
        )
        bumped = _bump_number(answer, rng)
        kind: ExampleKind
        if bumped is not None:
            negative, kind = bumped, "number_swap"
        else:
            donors = [
                q for q in chosen if q.relevant_ids != question.relevant_ids and q.answers
            ] or [q for q in pool if q.relevant_ids != question.relevant_ids]
            if not donors:
                continue
            negative, kind = donors[(i * 7 + 3) % len(donors)].answers[0], "swapped_answer"
        examples.append(
            LabeledExample(
                id=f"{question.id}:{kind}",
                question=question.text,
                context=context,
                answer=negative,
                label="unfaithful",
                kind=kind,
            )
        )
    return examples
