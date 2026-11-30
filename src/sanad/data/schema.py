"""Typed containers for QA-style retrieval datasets."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from functools import cached_property

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["Passage", "QADataset", "Question", "passage_id"]


def passage_id(text: str, *, prefix: str = "p") -> str:
    """Stable content-addressed id for a passage, so ids survive re-downloads and reordering."""
    digest = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
    return f"{prefix}-{digest}"


class Passage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    text: str
    title: str = ""


class Question(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    text: str
    relevant_ids: tuple[str, ...] = Field(min_length=1)
    """Ids of passages that answer the question (binary relevance)."""
    answers: tuple[str, ...] = ()
    """Reference answer strings, if the source dataset has them."""


class QADataset(BaseModel):
    """A passage corpus plus questions with relevance judgements."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    license: str
    source: str
    passages: tuple[Passage, ...]
    questions: tuple[Question, ...]

    @model_validator(mode="after")
    def _check_references(self) -> QADataset:
        ids = [p.id for p in self.passages]
        if len(ids) != len(set(ids)):
            raise ValueError(f"dataset {self.name!r} has duplicate passage ids")
        known = set(ids)
        for q in self.questions:
            missing = [pid for pid in q.relevant_ids if pid not in known]
            if missing:
                raise ValueError(f"question {q.id!r} references unknown passages {missing}")
        return self

    @cached_property
    def passage_by_id(self) -> dict[str, Passage]:
        return {p.id: p for p in self.passages}

    def subset(self, question_ids: Iterable[str], *, name: str | None = None) -> QADataset:
        """Same corpus, restricted to the given questions (order preserved from the input)."""
        by_id = {q.id: q for q in self.questions}
        return self.model_copy(
            update={
                "questions": tuple(by_id[qid] for qid in question_ids),
                "name": name or self.name,
            }
        )
