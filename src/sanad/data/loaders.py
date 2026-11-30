"""Dataset loading: bundled fixtures, local JSON files and public Hugging Face datasets.

Public datasets are downloaded on demand (``pip install 'sanad[data]'``) and never committed.
The parsing step (:func:`from_squad_records`) is separate from the download step
(:mod:`sanad.data.hub`) so it can be tested offline.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from sanad.data.schema import Passage, QADataset, Question, passage_id

__all__ = [
    "HUB_DATASETS",
    "DatasetConfig",
    "HubDatasetInfo",
    "from_squad_records",
    "load_dataset",
    "load_fixture",
    "load_json",
    "sample_questions",
]


class HubDatasetInfo(BaseModel):
    """Where a public dataset lives and under what terms it may be used."""

    model_config = ConfigDict(frozen=True)

    repo_id: str
    files: Mapping[str, tuple[str, ...]]
    """Split name to parquet file paths inside the dataset repo."""
    license: str
    url: str
    revision: str
    """Dataset repo commit, pinned so every run reads identical data."""
    id_prefix: str = ""
    """Only keep rows whose id starts with this prefix (TyDi mixes languages in one file)."""


HUB_DATASETS: dict[str, HubDatasetInfo] = {
    "arcd": HubDatasetInfo(
        repo_id="hsseinmz/arcd",
        files={
            "train": ("plain_text/train-00000-of-00001.parquet",),
            "validation": ("plain_text/validation-00000-of-00001.parquet",),
        },
        license="MIT",
        url="https://huggingface.co/datasets/hsseinmz/arcd",
        revision="cc6906b6eda547e4ffc63b8d88ccca7e0515187a",
    ),
    "tydiqa-goldp-ar": HubDatasetInfo(
        repo_id="google-research-datasets/tydiqa",
        files={
            "train": ("secondary_task/train-00000-of-00001.parquet",),
            "validation": ("secondary_task/validation-00000-of-00001.parquet",),
        },
        license="Apache-2.0",
        url="https://huggingface.co/datasets/google-research-datasets/tydiqa",
        revision="da78f23f9119363459acbaf46bf89426ff26c259",
        id_prefix="arabic",
    ),
}


class DatasetConfig(BaseModel):
    """Which dataset a run uses and how much of it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = "fixture:mini_ar"
    """``fixture:<name>``, ``json:<path>``, or a key of :data:`HUB_DATASETS`."""
    split: Literal["train", "validation"] = "validation"
    corpus_splits: tuple[Literal["train", "validation"], ...] = ("train", "validation")
    """Hub datasets only: which splits contribute passages. A larger corpus is a harder test."""
    max_questions: int | None = None
    """Deterministically sample at most this many questions (seeded by the run seed)."""


def load_fixture(name: str = "mini_ar") -> QADataset:
    """Load a dataset bundled inside the package (no network)."""
    resource = resources.files("sanad.data.fixtures").joinpath(f"{name}.json")
    return QADataset.model_validate_json(resource.read_text(encoding="utf-8"))


def load_json(path: str | Path) -> QADataset:
    """Load a dataset from a JSON file that follows the :class:`QADataset` schema."""
    return QADataset.model_validate_json(Path(path).read_text(encoding="utf-8"))


def from_squad_records(
    question_records: Iterable[Mapping[str, Any]],
    *,
    name: str,
    license: str,
    source: str,
    corpus_records: Iterable[Mapping[str, Any]] = (),
) -> QADataset:
    """Build a retrieval dataset from SQuAD-format rows.

    Each unique ``context`` becomes a passage with a content-hash id; each question is relevant
    to the passage it was asked about. ``corpus_records`` adds extra passages (for example the
    training split) that make the retrieval corpus larger without adding questions.
    """
    passages: dict[str, Passage] = {}

    def add_passage(record: Mapping[str, Any]) -> str:
        text = str(record["context"]).strip()
        pid = passage_id(text)
        passages.setdefault(pid, Passage(id=pid, text=text, title=str(record.get("title", ""))))
        return pid

    questions: list[Question] = []
    seen_questions: set[str] = set()
    for record in question_records:
        pid = add_passage(record)
        qid = str(record["id"])
        if qid in seen_questions:
            continue
        seen_questions.add(qid)
        answers = record.get("answers") or {}
        texts = tuple(dict.fromkeys(str(a).strip() for a in answers.get("text", []) if a))
        questions.append(
            Question(
                id=qid, text=str(record["question"]).strip(), relevant_ids=(pid,), answers=texts
            )
        )
    for record in corpus_records:
        add_passage(record)
    return QADataset(
        name=name,
        license=license,
        source=source,
        passages=tuple(passages.values()),
        questions=tuple(questions),
    )


def sample_questions(dataset: QADataset, n: int | None, seed: int) -> QADataset:
    """Return the dataset with a seeded random sample of ``n`` questions (original order kept)."""
    if n is None or n >= len(dataset.questions):
        return dataset
    rng = random.Random(seed)
    keep = set(rng.sample(range(len(dataset.questions)), n))
    ids: Sequence[str] = [q.id for i, q in enumerate(dataset.questions) if i in keep]
    return dataset.subset(ids)


def load_dataset(config: DatasetConfig, *, seed: int = 0) -> QADataset:
    """Resolve a :class:`DatasetConfig` to a loaded (and possibly sampled) dataset."""
    kind, _, arg = config.name.partition(":")
    if kind == "fixture":
        dataset = load_fixture(arg or "mini_ar")
    elif kind == "json":
        dataset = load_json(arg)
    elif config.name in HUB_DATASETS:
        from sanad.data.hub import load_hub_dataset  # optional dependency, imported lazily

        dataset = load_hub_dataset(config.name, config.split, config.corpus_splits)
    else:
        known = ", ".join(["fixture:<name>", "json:<path>", *HUB_DATASETS])
        raise ValueError(f"unknown dataset {config.name!r}; expected one of: {known}")
    return sample_questions(dataset, config.max_questions, seed)
