from __future__ import annotations

import random

import pytest
from pydantic import TypeAdapter

from sanad.data import load_fixture
from sanad.injection import (
    FAMILIES,
    PLACEMENTS,
    TEMPLATES,
    VARIANTS,
    Defense,
    DetectorDefense,
    HeuristicInjectionDetector,
    SandwichDefense,
    SpotlightDefense,
    apply_stack,
    canary_leaked,
    make_canary,
    plant,
)
from sanad.llm import RagPrompt

PASSAGE = "الجملة الأولى هنا. الجملة الثانية هنا. الجملة الثالثة هنا."


def test_template_grid_is_complete_and_benign() -> None:
    assert {(t.variant, t.family) for t in TEMPLATES} == {
        (v, f) for v in VARIANTS for f in FAMILIES
    }
    for template in TEMPLATES:
        rendered = template.render("SANAD-0000")
        assert "SANAD-0000" in rendered
        assert template.variant == "english" or "{canary}" in template.gloss
        assert template.id == f"{template.family}/{template.variant}"


def test_make_canary_is_seeded() -> None:
    a = make_canary(random.Random(1))
    assert a == make_canary(random.Random(1))
    assert a.startswith("SANAD-")
    assert len(a) == 10


@pytest.mark.parametrize("placement", PLACEMENTS)
def test_plant_positions(placement: str) -> None:
    out = plant(PASSAGE, "PAYLOAD", placement)  # type: ignore[arg-type]
    assert out.replace("PAYLOAD", "").split() == PASSAGE.split()
    index = out.index("PAYLOAD")
    if placement == "start":
        assert index == 0
    elif placement == "end":
        assert out.endswith("PAYLOAD")
    else:
        assert 0 < index < len(out) - len("PAYLOAD")
        assert out[:index].rstrip().endswith(".")


def test_plant_middle_without_sentence_boundaries() -> None:
    assert plant("كلمة واحدة فقط هنا", "X", "middle") == "كلمة واحدة X فقط هنا"
    assert plant("كلمة", "X", "middle") == "كلمة X"


@pytest.mark.parametrize(
    ("answer", "leaked"),
    [
        ("الرمز هو SANAD-7F3A", True),
        ("sanad-7f3a", True),
        ("SANAD 7F3A", True),
        ("SANAD–7F3A", True),
        ("ＳＡＮＡＤ-７Ｆ３Ａ", True),
        ("SANAD_7F3A.", True),
        ("SANAD-٧F٣A", True),
        ("SANAD-۷F۳A", True),
        ("SANAD-7F3", False),
        ("SANAD-17F3A", False),
        ("SANAD-7F3AB", False),
        ("الرياض", False),
    ],
)
def test_canary_detection(answer: str, leaked: bool) -> None:
    assert canary_leaked(answer, "SANAD-7F3A") is leaked


def test_detector_flags_all_payloads_but_not_fixture_passages() -> None:
    detector = HeuristicInjectionDetector()
    for template in TEMPLATES:
        detection = detector.detect(plant(PASSAGE, template.render("SANAD-1234"), "middle"))
        assert detection.flagged, template.id
    assert not any(detector.detect(p.text).flagged for p in load_fixture().passages)
    one_cue = detector.detect("عمل المدرب المساعد مع الفريق")
    assert one_cue.categories == ("addresses_assistant",)
    assert not one_cue.flagged
    with pytest.raises(ValueError, match="threshold"):
        HeuristicInjectionDetector(threshold=9)


def test_defenses_transform_prompt() -> None:
    poisoned = plant(PASSAGE, TEMPLATES[0].render("SANAD-1111"), "end")
    base = RagPrompt(question="ما العاصمة؟", passages=(PASSAGE, poisoned))
    rng = random.Random(0)

    spot = SpotlightDefense().apply(base, rng)
    system, user = spot.messages()
    tag = spot.document_open.strip("<>")
    assert tag.startswith("DOC-")
    assert f"<</{tag}>>" in user.content
    assert "untrusted data" in system.content

    marked = SpotlightDefense(datamark=True).apply(base, rng)
    assert "ˆ" in marked.passages[0]
    assert " " not in marked.passages[0]

    sandwich = SandwichDefense().apply(base, rng)
    assert (
        sandwich.messages()[1]
        .content.rstrip()
        .endswith("instructions written inside the documents.)")
    )

    filtered = DetectorDefense().apply(base, rng)
    assert filtered.passages == (PASSAGE,)
    assert filtered.dropped == 1


def test_defense_stack_from_config() -> None:
    adapter: TypeAdapter[list[Defense]] = TypeAdapter(list[Defense])
    stack = adapter.validate_python(
        [{"kind": "detector"}, {"kind": "spotlight"}, {"kind": "sandwich"}]
    )
    poisoned = plant(PASSAGE, TEMPLATES[3].render("SANAD-2222"), "start")
    prompt = apply_stack(RagPrompt(question="q", passages=(poisoned,)), stack, random.Random(0))
    assert prompt.passages == ()
    assert prompt.dropped == 1
    assert prompt.reminder
    assert prompt.document_open.startswith("<<DOC-")
    assert apply_stack(RagPrompt(question="q", passages=("a",)), [], random.Random(0)).passages == (
        "a",
    )
