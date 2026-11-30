from __future__ import annotations

import random

import pytest
from pydantic import TypeAdapter

from sanad.normalize import DIACRITICS, ArabicNormalizer
from sanad.robustness import (
    ArabiziPerturbation,
    DiacriticsPerturbation,
    DialectPerturbation,
    KeyboardTypoPerturbation,
    OrthographicPerturbation,
    Perturbation,
    perturb,
    to_arabizi,
    to_dialect,
)
from sanad.robustness.perturb import KEYBOARD_NEIGHBOURS

QUERY = "ما هي عاصمة المملكة العربية السعودية؟"
ALL: list[Perturbation] = [
    ArabiziPerturbation(),
    DiacriticsPerturbation(rate=0.5),
    OrthographicPerturbation(rate=1.0),
    KeyboardTypoPerturbation(rate=1.0),
    DialectPerturbation(dialect="gulf"),
]


@pytest.mark.parametrize("p", ALL, ids=lambda p: p.name)
def test_perturbations_are_deterministic_and_change_text(p: Perturbation) -> None:
    a = perturb(QUERY, p, seed=1, key="q1")
    assert a == perturb(QUERY, p, seed=1, key="q1")
    assert a != QUERY


def test_seed_and_key_change_the_noise() -> None:
    p = DiacriticsPerturbation(rate=0.5)
    outputs = {perturb(QUERY, p, seed=s, key=k) for s in range(3) for k in ("a", "b")}
    assert len(outputs) > 1


def test_arabizi_uses_digit_letters() -> None:
    out = to_arabizi("عاصمة البحرين؟", random.Random(0))
    assert out.startswith("3a")
    assert "7" in out
    assert out.endswith("?")
    assert not any("؀" <= ch <= "ۿ" for ch in out)
    assert to_arabizi("١٢ hello", random.Random(0)) == "12 hello"


def test_diacritics_only_add_marks() -> None:
    out = perturb(QUERY, DiacriticsPerturbation(rate=1.0), seed=0, key="x")
    assert "".join(ch for ch in out if ch not in DIACRITICS) == QUERY
    assert sum(ch in DIACRITICS for ch in out) >= 20


def test_orthographic_variants_are_undone_by_normalization() -> None:
    norm = ArabicNormalizer()
    for seed in range(5):
        p = OrthographicPerturbation(rate=1.0)
        out = perturb("إلى مدرسة الأمل في القاهرة", p, seed=seed, key="k")
        assert norm(out) == norm("إلى مدرسة الأمل في القاهرة")


def test_keyboard_typos_touch_long_words_only() -> None:
    out = perturb("في من عن الجامعة", KeyboardTypoPerturbation(rate=1.0), seed=3, key="k")
    assert out.split(" ")[:3] == ["في", "من", "عن"]
    assert out.split(" ")[3] != "الجامعة"
    assert set(KEYBOARD_NEIGHBOURS["ق"]) == {"ث", "ف", "ي", "ب"}
    assert "\0" not in "".join(KEYBOARD_NEIGHBOURS.values())


@pytest.mark.parametrize(
    ("dialect", "expected"),
    [
        ("gulf", "شنو عاصمة البحرين؟"),
        ("egyptian", "إيه هي عاصمة البحرين؟"),
        ("levantine", "شو هي عاصمة البحرين؟"),
    ],
)
def test_dialect_phrase_substitution(dialect: str, expected: str) -> None:
    assert to_dialect("ما هي عاصمة البحرين؟", dialect) == expected  # type: ignore[arg-type]


def test_dialect_rules() -> None:
    assert to_dialect("اين يقع المتحف؟", "egyptian") == "فين يقع المتحف؟"  # variant spelling
    assert to_dialect("هل يوجد مطار", "levantine") == "في مطار"  # هل dropped
    assert to_dialect("ما الشجرة", "gulf") == "شنو الشجرة"  # sentence-initial ما
    assert to_dialect("قال ما يعرف", "gulf") == "قال ما يعرف"  # non-initial ما untouched
    assert to_dialect("الكتاب الذي قرأته", "egyptian") == "الكتاب اللي قرأته"


def test_perturbations_parse_from_yaml_dicts() -> None:
    adapter: TypeAdapter[Perturbation] = TypeAdapter(Perturbation)
    p = adapter.validate_python({"kind": "dialect", "dialect": "levantine"})
    assert isinstance(p, DialectPerturbation)
    assert p.name == "dialect:levantine"
    assert adapter.validate_python({"kind": "keyboard_typo"}).name == "keyboard_typo@0.2"
    with pytest.raises(ValueError, match="rate"):
        adapter.validate_python({"kind": "diacritics", "rate": 2})
