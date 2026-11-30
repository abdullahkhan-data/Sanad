from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from sanad.answer_metrics import token_f1
from sanad.data import load_fixture
from sanad.faithfulness import (
    FaithfulnessJudge,
    Judgement,
    JudgeParseError,
    agreement,
    build_construction_set,
    load_labels,
    parse_judgement,
)
from sanad.faithfulness.relevance import AnswerRelevanceJudge, parse_relevance
from sanad.llm import ChatMessage, LLMError
from tests.conftest import FakeChatClient

# --------------------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    "raw",
    [
        '{"claims": [{"claim": "a", "verdict": "supported"}, {"claim": "b", "verdict": "no"}]}',
        'Sure! Here it is:\n```json\n{"claims": [{"claim": "a", "verdict": "Supported"},'
        ' {"claim": "b", "verdict": "not-supported"}]}\n```',
        'تحليل: {"note": 1} ثم {"claims": [{"text": "a", "label": "مدعوم"},'
        ' {"claim": "b", "verdict": "غير مدعوم"}]}',
        '[{"claim": "a", "verdict": "supported"}, {"claim": "b", "verdict": "neutral"}]',
    ],
)
def test_parse_judgement_tolerates_common_formats(raw: str) -> None:
    judgement = parse_judgement(raw)
    assert [c.verdict for c in judgement.claims] == ["supported", "unsupported"]
    assert judgement.score == 0.5
    assert judgement.label == "unfaithful"


@pytest.mark.parametrize(
    "raw",
    ["no json here", '{"claims": "x"}', '{"claims": [{"claim": "a", "verdict": "maybe"}]}', "[1]"],
)
def test_parse_judgement_rejects_bad_shapes(raw: str) -> None:
    with pytest.raises(JudgeParseError):
        parse_judgement(raw)


def test_empty_claims_have_no_label() -> None:
    judgement = parse_judgement('{"claims": []}')
    assert judgement.score is None
    assert judgement.label is None
    assert Judgement(claims=()).label is None


# --------------------------------------------------------------------------- judge


def test_judge_repairs_once_then_succeeds() -> None:
    replies = iter(["not json", '{"claims": [{"claim": "c", "verdict": "contradicted"}]}'])
    client = FakeChatClient(lambda m, j: next(replies))
    outcome = FaithfulnessJudge(client).judge("q", ["ctx a", "ctx b"], "answer")
    assert outcome.attempts == 2
    assert outcome.judgement is not None
    assert outcome.judgement.label == "unfaithful"
    first_messages, json_mode = client.calls[0]
    assert json_mode
    assert "ctx a\n\nctx b" in first_messages[1].content
    repair_messages = client.calls[1][0]
    assert repair_messages[-2].role == "assistant"
    assert "not valid JSON" in repair_messages[-1].content


def test_judge_records_failures() -> None:
    outcome = FaithfulnessJudge(FakeChatClient(lambda m, j: "nope"), max_attempts=2).judge(
        "q", "c", "a"
    )
    assert outcome.judgement is None
    assert outcome.error is not None
    assert outcome.attempts == 2

    def broken(messages: Sequence[ChatMessage], json_mode: bool) -> str:
        raise LLMError("down")

    failed = FaithfulnessJudge(FakeChatClient(broken)).judge("q", "c", "a")
    assert failed.error == "llm_error: down"
    with pytest.raises(ValueError, match="at least 1"):
        FaithfulnessJudge(FakeChatClient(broken), max_attempts=0)


# --------------------------------------------------------------------------- calibration


def test_agreement_report() -> None:
    report = agreement(
        ["faithful", "faithful", "unfaithful", "unfaithful"],
        ["faithful", "unfaithful", "unfaithful", "unfaithful"],
    )
    assert report.n == 4
    assert report.accuracy == 0.75
    assert report.kappa == pytest.approx(0.5)
    assert report.confusion["faithful"] == {"faithful": 1, "unfaithful": 1}
    with pytest.raises(ValueError, match="equal length"):
        agreement(["a"], [])
    with pytest.raises(ValueError, match="no labelled"):
        agreement([], [])


def test_construction_set_is_balanced_and_seeded() -> None:
    dataset = load_fixture()
    examples = build_construction_set(dataset, 8, seed=2)
    assert examples == build_construction_set(dataset, 8, seed=2)
    positives = [e for e in examples if e.label == "faithful"]
    negatives = [e for e in examples if e.label == "unfaithful"]
    assert len(positives) == len(negatives) == 8
    for neg in negatives:
        assert neg.kind in {"number_swap", "swapped_answer"}
        gold = next(p for p in positives if p.id.split(":")[0] == neg.id.split(":")[0])
        assert neg.answer != gold.answer
        assert neg.context == gold.context


def test_number_swap_changes_a_number() -> None:
    dataset = load_fixture().subset(["q05"])
    examples = build_construction_set(dataset, 1, seed=0)
    swapped = examples[1]
    assert swapped.kind == "number_swap"
    assert swapped.answer != "عام 2010"
    assert swapped.answer.startswith("عام 20")


def test_load_labels(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    rows = [
        {"id": "1", "question": "q", "context": "c", "answer": "a", "label": "faithful"},
        {"id": "2", "question": "q", "context": "c", "answer": "b", "label": "unfaithful"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    labels = load_labels(path)
    assert [x.label for x in labels] == ["faithful", "unfaithful"]
    assert labels[0].kind == "human"


# --------------------------------------------------------------------------- answer F1


def test_token_f1_arabic() -> None:
    assert token_f1("الرياض", ["الرياض"]) == 1.0
    assert token_f1("هي مدينة الرياض", ["الرياض"]) == pytest.approx(2 / 3)
    assert token_f1("الرياضُ", ["مدينة جدة", "الرياض"]) == 1.0  # best reference, normalized
    assert token_f1("", ["الرياض"]) == 0.0
    assert token_f1("الرياض", []) == 0.0


# --------------------------------------------------------------------------- answer relevance


@pytest.mark.parametrize(
    ("reply", "score"),
    [
        ('{"relevance": "yes"}', 1.0),
        ('Sure: {"relevance": "Partial"}', 0.5),
        ('{"relevance": "لا"}', 0.0),
        ("no", 0.0),
        ("[1, 2]", None),
        ("maybe", None),
    ],
)
def test_parse_relevance(reply: str, score: float | None) -> None:
    assert parse_relevance(reply) == score


def test_relevance_judge_handles_errors() -> None:
    assert (
        AnswerRelevanceJudge(FakeChatClient(lambda m, j: '{"relevance": "yes"}')).score("q", "a")
        == 1.0
    )

    def down(messages: Sequence[ChatMessage], json_mode: bool) -> str:
        raise LLMError("x")

    assert AnswerRelevanceJudge(FakeChatClient(down)).score("q", "a") is None
