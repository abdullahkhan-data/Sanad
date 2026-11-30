from __future__ import annotations

import pytest

from sanad.analysis import Analyzer, AnalyzerConfig, tokenize
from sanad.normalize import ArabicNormalizer, NormalizationConfig, strip_diacritics


@pytest.fixture
def norm() -> ArabicNormalizer:
    return ArabicNormalizer()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("أحمد إبراهيم آمنة ٱلله", "احمد ابراهيم امنه الله"),  # alef variants + taa marbuta
        ("مستشفى على", "مستشفي علي"),  # alef maqsura
        ("مدرسة", "مدرسه"),  # taa marbuta
        ("العَرَبِيَّةُ", "العربيه"),  # diacritics incl. shadda
        ("جمـــيل", "جميل"),  # tatweel
        ("عام ٢٠٢٤ و۱۴۰۳", "عام 2024 و1403"),  # Arabic-Indic and extended digits
        ("Ya 7abibi", "ya 7abibi"),  # Latin lowercased for Arabizi matching
        ("ﻻ", "لا"),  # presentation-form ligature via NFKC
        ("  كلمة \n\t أخرى  ", "كلمه اخري"),  # whitespace collapsed
    ],
)
def test_default_rules(norm: ArabicNormalizer, raw: str, expected: str) -> None:
    assert norm(raw) == expected


def test_hamza_carriers_are_opt_in() -> None:
    assert ArabicNormalizer()("مسؤول رئيس") == "مسؤول رئيس"
    unify = ArabicNormalizer(NormalizationConfig(unify_hamza_carriers=True))
    assert unify("مسؤول رئيس") == "مسوول رييس"


def test_each_rule_can_be_disabled() -> None:
    off = ArabicNormalizer(NormalizationConfig.none())
    text = "إِلَى المدرسةِ ٣ ـ Ab"
    assert off(text) == text


def test_strip_diacritics_only() -> None:
    assert strip_diacritics("إِلَى ٣") == "إلى ٣"


def test_normalizer_is_idempotent(norm: ArabicNormalizer) -> None:
    text = "إِنَّ الطّالِبَةَ ذهبَتْ إلى المكتبةِ ٣ مرّات"
    once = norm(text)
    assert norm(once) == once


def test_tokenize_keeps_diacritics_inside_words() -> None:
    assert tokenize("الْمَدْرَسَةُ، جميلة!") == ["الْمَدْرَسَةُ", "جميلة"]
    assert tokenize("SANAD-7F3A") == ["SANAD", "7F3A"]


def test_analyzer_strips_definite_article_prefixes() -> None:
    analyzer = Analyzer()
    assert analyzer("والكتاب بالقلم للطالب الطب") == ["كتاب", "قلم", "طالب", "طب"]
    # Too short to strip: "ال" alone or leaving one letter.
    assert analyzer("الف") == ["الف"]


def test_analyzer_stopwords_and_no_stemming() -> None:
    analyzer = Analyzer(AnalyzerConfig(strip_definite_article=False, remove_stopwords=True))
    assert analyzer("ما هي عاصمة السعودية في آسيا") == ["عاصمه", "السعوديه", "اسيا"]
    assert "في" in analyzer.stopwords
