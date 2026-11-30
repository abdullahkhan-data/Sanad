from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from sanad.data import (
    DatasetConfig,
    QADataset,
    from_squad_records,
    load_dataset,
    load_fixture,
    passage_id,
    sample_questions,
)

SQUAD_ROWS: list[dict[str, Any]] = [
    {
        "id": "1",
        "title": "النيل",
        "context": "نهر النيل أطول أنهار أفريقيا.",
        "question": "ما أطول نهر في أفريقيا؟",
        "answers": {"text": ["نهر النيل", "نهر النيل"], "answer_start": [0, 0]},
    },
    {
        "id": "2",
        "title": "النيل",
        "context": "نهر النيل أطول أنهار أفريقيا.",
        "question": "  هل النيل طويل؟ ",
        "answers": {"text": [], "answer_start": []},
    },
    {"id": "2", "context": "مكرر", "question": "مكرر", "answers": None},
]


def test_fixture_is_valid_and_consistent() -> None:
    dataset = load_fixture()
    assert dataset.license == "Apache-2.0"
    assert len(dataset.passages) == 18
    assert len(dataset.questions) == 20
    assert all(q.answers for q in dataset.questions)
    assert dataset.passage_by_id["p01"].title == "الرياض"


def test_from_squad_records_dedupes_and_hashes() -> None:
    corpus_extra = [{"id": "x", "context": "نص إضافي في المدونة", "question": "?"}]
    dataset = from_squad_records(
        SQUAD_ROWS, corpus_records=corpus_extra, name="t", license="MIT", source="test"
    )
    assert len(dataset.questions) == 2  # duplicate id "2" dropped
    assert len(dataset.passages) == 3  # shared context + duplicate's context + corpus extra
    first = dataset.questions[0]
    assert first.answers == ("نهر النيل",)
    assert first.relevant_ids == (passage_id("نهر النيل أطول أنهار أفريقيا."),)
    assert dataset.questions[1].text == "هل النيل طويل؟"


def test_dataset_validation_rejects_bad_references() -> None:
    with pytest.raises(ValueError, match="unknown passages"):
        QADataset.model_validate(
            {
                "name": "bad",
                "license": "x",
                "source": "x",
                "passages": [{"id": "a", "text": "t"}],
                "questions": [{"id": "q", "text": "t", "relevant_ids": ["b"]}],
            }
        )
    with pytest.raises(ValueError, match="duplicate passage"):
        QADataset.model_validate(
            {
                "name": "bad",
                "license": "x",
                "source": "x",
                "passages": [{"id": "a", "text": "t"}, {"id": "a", "text": "u"}],
                "questions": [],
            }
        )


def test_sampling_is_seeded_and_order_preserving() -> None:
    dataset = load_fixture()
    a = sample_questions(dataset, 5, seed=3)
    assert [q.id for q in a.questions] == [q.id for q in sample_questions(dataset, 5, 3).questions]
    assert [q.id for q in a.questions] == sorted(q.id for q in a.questions)
    assert sample_questions(dataset, None, 0) is dataset
    assert sample_questions(dataset, 100, 0) is dataset


def test_load_dataset_dispatch(tmp_path: Path) -> None:
    fixture = load_dataset(DatasetConfig(max_questions=4), seed=1)
    assert len(fixture.questions) == 4
    path = tmp_path / "d.json"
    path.write_text(load_fixture().model_dump_json(), encoding="utf-8")
    assert len(load_dataset(DatasetConfig(name=f"json:{path}")).questions) == 20
    with pytest.raises(ValueError, match="unknown dataset"):
        load_dataset(DatasetConfig(name="nope"))
