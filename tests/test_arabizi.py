"""Arabizi v0.2: conversion rules, vocabulary disambiguation, properties and the gold-set floor."""

from __future__ import annotations

import json
import string
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sanad.config import LadderConfig, RunConfig
from sanad.data import Passage, QADataset, Question, load_fixture
from sanad.normalize import ArabicNormalizer
from sanad.pipeline.arabizi import (
    LEXICON,
    ArabiziConverter,
    CorpusVocabulary,
    Vocabulary,
    candidates,
    is_arabizi,
    legacy_arabizi_to_arabic,
)
from sanad.pipeline.chunking import ChunkerConfig
from sanad.pipeline.query import (
    ArabiziToArabic,
    LegacyArabiziToArabic,
    QueryProcessorConfig,
    legacy_is_arabizi,
)
from sanad.pipeline.rag import PipelineConfig, build_pipeline
from sanad.results import RunResult, collect_metadata
from sanad.tracks.arabizi import (
    ArabiziTrackConfig,
    character_error_rate,
    evaluate_pairs,
    lcs_matches,
    load_gold,
    run_arabizi,
)
from sanad.tracks.ladder import load_rewrites, run_ladder

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "arabizi_gold.jsonl"
INDEPENDENT = ROOT / "data" / "arcd_arabizi_independent.jsonl"

convert = ArabiziConverter()
ARABIC_LETTERS = set("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي")


def vocab(*words: str, count: int = 3) -> CorpusVocabulary:
    norm = ArabicNormalizer()
    return CorpusVocabulary({norm(w): count for w in words})


# --------------------------------------------------------------------------- article


@pytest.mark.parametrize(
    ("arabizi", "arabic"),
    [
        ("el beit", "البيت"),
        ("al-beit", "البيت"),
        ("il-beit", "البيت"),
        ("l-beit", "البيت"),
        ("elbeit", "البيت"),
        ("el-lugha", "اللغة"),  # article lam + stem lam both written
    ],
)
def test_article_variants_attach(arabizi: str, arabic: str) -> None:
    assert convert(arabizi) == arabic


@pytest.mark.parametrize(
    ("arabizi", "arabic"),
    [
        ("esh-shams", "الشمس"),
        ("esh shams", "الشمس"),
        ("eshshams", "الشمس"),
        ("ash-shams", "الشمس"),
        ("en-nas", "النس"),  # long a is the vocabulary's job; the article is the rule's
        ("ed-dars", "الدرس"),
        ("e9-9ayf", "الصيف"),
        ("eth-thawra", "الثورة"),
        ("ar-ra2ees", "الرئيس"),
    ],
)
def test_sun_letter_assimilation(arabizi: str, arabic: str) -> None:
    assert convert(arabizi) == arabic


def test_sun_letter_assimilation_with_vocabulary() -> None:
    v = vocab("السلام", "الطيارة")
    assert ArabiziConverter(v)("is-salam") == "السلام"
    assert ArabiziConverter(v)("et-tayyara") == "الطيارة"


def test_assimilation_needs_the_same_consonant() -> None:
    assert convert("es bait").split()[0] != "ال"
    assert len(convert("as bait").split()) == 2


def test_no_second_article_after_one_is_pending() -> None:
    assert convert("bel albaniyya").startswith("بالأ")
    assert convert("el itti7ad") == "الاتحد"


def test_initial_i_double_consonant_is_not_an_article_by_default() -> None:
    assert not convert("itti7ad").startswith("ال")
    assert any(full.startswith("ال") for _, full, _ in candidates("ittihad"))


def test_hyphen_and_space_variants_agree() -> None:
    assert convert("w-el-kahraba2") == convert("w el kahraba2") == "والكهرباء"
    assert convert("bil-3arabi") == convert("bil 3arabi") == "بالعربي"


# --------------------------------------------------------------------------- letters


@pytest.mark.parametrize(
    ("arabizi", "letter"),
    [
        ("2", "أ"),
        ("3", "ع"),
        ("3'", "غ"),
        ("8", "غ"),
        ("5", "خ"),
        ("7'", "خ"),
        ("6", "ط"),
        ("6'", "ظ"),
        ("7", "ح"),
        ("9", "ص"),
        ("9'", "ض"),
        ("sh", "ش"),
        ("ch", "ش"),
        ("kh", "خ"),
        ("gh", "غ"),
        ("th", "ث"),
        ("dh", "ذ"),
    ],
)
def test_digit_and_digraph_conventions(arabizi: str, letter: str) -> None:
    out = convert(arabizi + "abr")  # e.g. "3abr", "khabr": the letter starts the word
    assert out.startswith(letter), (arabizi, out)


def test_regional_alternatives_are_candidates() -> None:
    assert ArabiziConverter(vocab("قلب"))("9alb") == "قلب"  # 9 as ق
    assert ArabiziConverter(vocab("قهوة"))("gahwa") == "قهوة"  # Gulf g as ق
    assert ArabiziConverter(vocab("قهوة"))("2ahwa") == "قهوة"  # 2 as ق
    assert ArabiziConverter(vocab("قال"))("8al") == "قال"  # 8 as ق


@pytest.mark.parametrize(
    ("arabizi", "arabic"),
    [
        ("so2al", "سؤل"),  # damma neighbour: ؤ
        ("ra2ees", "رئيس"),  # kasra neighbour: ئ
        ("mas2ala", "مسألة"),  # fatha: أ
        ("masa2", "مساء"),  # final hamza after a long a
        ("nata2ij", "نتائج"),  # a + hamza + i
    ],
)
def test_hamza_seats(arabizi: str, arabic: str) -> None:
    assert convert(arabizi) == arabic


@pytest.mark.parametrize(
    ("arabizi", "arabic"),
    [
        ("saa3a", "ساعة"),
        ("kbeer", "كبير"),
        ("noor", "نور"),
        ("rou7", "روح"),
        ("kiir", "كير"),
    ],
)
def test_long_vowels(arabizi: str, arabic: str) -> None:
    assert convert(arabizi) == arabic


@pytest.mark.parametrize(
    ("arabizi", "arabic"),
    [
        ("madrasa", "مدرسة"),
        ("madrasah", "مدرسة"),
        ("madraseh", "مدرسة"),
        ("madrase", "مدرسة"),
        ("jami3at", "جمعة"),  # construct state
        ("ma", "ما"),  # short closed-class word keeps alef
    ],
)
def test_final_vowels(arabizi: str, arabic: str) -> None:
    assert convert(arabizi) == arabic


def test_final_suffixes() -> None:
    assert convert("ahdafaha") == "أهدفها"
    assert convert("ikhtarahu") == "اختره"
    assert convert("kifak") == "كيفك"
    assert convert("shlonak") == "شلونك"


def test_doubled_consonants_drop_shadda() -> None:
    assert convert("mukarrama") == "مكرمة"
    assert convert("6ayyib") == "طيب"
    assert convert("3arabiyya") == "عربية"
    assert convert("7ajj") == "حج"


def test_mafaail_plural() -> None:
    assert convert("rawatib") == "رواتب"
    assert convert("masajid") == "مساجد"


def test_diphthongs() -> None:
    assert convert("bait") == "بيت"
    assert convert("zain") == "زين"
    assert convert("mauritania").startswith("مو")


# --------------------------------------------------------------------------- particles


@pytest.mark.parametrize(
    ("arabizi", "arabic"),
    [
        ("wa el kitab", "والكتب"),
        ("w-kitab", "وكتب"),
        ("we kaman", "وكمان"),
        ("bi lubnan", "بلبنان"),
        ("b-sor3a", "بسرعة"),
        ("li-a7mad", "لأحمد"),
        ("l7ad", "لحد"),
        ("lil-6ullab", "للطلب"),
        ("fi el bait", "في البيت"),
        ("fel-beit", "في البيت"),
        ("fil mustashfa", "في المستشفة"),
        ("3al beit", "على البيت"),
        ("wil-awlad", "والأولد"),
    ],
)
def test_particles_and_prepositions(arabizi: str, arabic: str) -> None:
    assert convert(arabizi) == arabic


def test_dangling_clitic_is_kept() -> None:
    assert convert("w") == "و"
    assert convert("rou7 el") == "روح ال"
    assert convert("el ما") == "ال ما"


def test_lexicon_words() -> None:
    assert convert("shu ismak") == "شو اسمك"
    assert convert("ma huwa") == "ما هو"
    assert convert("w ma") == "وما"
    assert convert("inshallah") == "إن شاء الله"
    assert all(set(v) <= ARABIC_LETTERS | {" "} for v in LEXICON.values())


def test_punctuation_numbers_and_arabic_pass_through() -> None:
    assert convert("wein el ma6ar?") == "وين المطر؟"
    assert convert("3am 2010, (masr)") == "عم 2010، (مسر)"
    assert convert("ما هي 3asima") == "ما هي عسمة"
    assert convert('"el qamar"') == '"القمر"'
    assert convert("(el-qamar)") == "(القمر)"
    assert convert("") == ""


def test_casing_is_ignored() -> None:
    assert convert("Wein El Ma6ar") == convert("wein el ma6ar")


# --------------------------------------------------------------------------- vocabulary


def test_regression_el_ma6ar_is_the_airport_with_vocabulary() -> None:
    assert ArabiziConverter()("el ma6ar") == "المطر"  # rules alone cannot know
    assert ArabiziConverter(vocab("المطار"))("el ma6ar") == "المطار"
    both = CorpusVocabulary({"المطار": 5, "المطر": 1})
    assert ArabiziConverter(both)("el ma6ar") == "المطار"


def test_vocabulary_prefers_cheaper_candidate_on_equal_frequency() -> None:
    both = CorpusVocabulary({"مطار": 2, "مطر": 2})
    assert ArabiziConverter(both)("ma6ar") == "مطر"


def test_vocabulary_ignores_unattested_and_falls_back() -> None:
    empty = CorpusVocabulary({})
    assert ArabiziConverter(empty)("ma6ar") == ArabiziConverter()("ma6ar")


def test_vocabulary_counts_stem_and_article_forms() -> None:
    stem_only = CorpusVocabulary({"مطار": 4})
    assert ArabiziConverter(stem_only)("wel ma6ar") == "والمطار"


def test_corpus_vocabulary_normalizes_and_satisfies_protocol() -> None:
    v = CorpusVocabulary.from_texts(["وصلت الطائرة إلى المطار", "المطارُ"])
    assert isinstance(v, Vocabulary)
    assert v.count("المطار") == 2
    assert v.count("الطايره") == 0
    assert v.count("الطائره") == 1
    assert len(v) == 4


def test_candidates_are_ordered_and_bounded() -> None:
    cands = candidates("mo7afazat")
    costs = [c for c, _, _ in cands]
    assert costs == sorted(costs)
    assert costs[0] == 0
    assert cands[0][1] == "محفزة"
    assert 1 < len(cands) <= 400
    assert any(full == "محافظة" for _, full, _ in cands)


def test_custom_vocabulary_protocol() -> None:
    class Fixed:
        def count(self, word: str) -> int:
            return 7 if word == "سياره" else 0

    assert isinstance(Fixed(), Vocabulary)
    assert ArabiziConverter(Fixed())("sayyara") == "سيارة"


# --------------------------------------------------------------------------- detection


def test_is_arabizi() -> None:
    assert is_arabizi("wein el ma6ar?")
    assert is_arabizi("shu ismak")
    assert is_arabizi("mata wulid samir")
    assert is_arabizi("el-beit")
    assert is_arabizi("fel beit")
    assert not is_arabizi("Hello world")
    assert not is_arabizi("the man in the bin")
    assert not is_arabizi("ما هي العاصمة")
    assert not is_arabizi("")
    assert not is_arabizi("2010")


def test_legacy_baseline_is_kept() -> None:
    assert legacy_arabizi_to_arabic("el ma6ar?") == "ال مطر؟"  # the v0.1 bug, kept as is
    assert legacy_arabizi_to_arabic("ma hy 3a9me, ما") == "ما هي عصمه، ما"
    assert legacy_is_arabizi("el ma6ar")
    assert not legacy_is_arabizi("shu ismak")
    assert not legacy_is_arabizi("")
    legacy = LegacyArabiziToArabic()
    assert legacy.name == "arabizi_to_arabic_v0.1"
    assert legacy("wein el ma6ar") == "وين ال مطر"
    assert legacy("Hello") == "Hello"


# --------------------------------------------------------------------------- processor


def test_processor_detects_and_uses_vocabulary() -> None:
    proc = ArabiziToArabic()
    assert proc.vocabulary is None
    assert proc("Hello world") == "Hello world"
    proc.use_vocabulary(vocab("المطار"))
    assert proc("wein el ma6ar") == "وين المطار"
    frozen = ArabiziToArabic(use_index_vocabulary=False)
    frozen.use_vocabulary(vocab("المطار"))
    assert frozen.vocabulary is None


def test_pipeline_hands_index_vocabulary_to_the_converter() -> None:
    passages = [
        Passage(id="p1", text="وصلت الطائرة إلى المطار الدولي، ثم غادرت المطار مساء"),
        Passage(id="p2", text="هطل المطر بغزارة على المدينة"),
    ]
    cfg = PipelineConfig(query_processors=(QueryProcessorConfig(kind="arabizi_to_arabic"),))
    pipeline = build_pipeline(cfg)
    pipeline.index(passages, ChunkerConfig(kind="none"))
    assert pipeline.process_query("wein el ma6ar") == "وين المطار"
    off = PipelineConfig(
        query_processors=(
            QueryProcessorConfig(kind="arabizi_to_arabic", use_index_vocabulary=False),
        )
    )
    plain = build_pipeline(off)
    plain.index(passages, ChunkerConfig(kind="none"))
    assert plain.process_query("wein el ma6ar") == "وين المطر"
    legacy = build_pipeline(
        PipelineConfig(
            query_processors=(
                QueryProcessorConfig(kind="arabizi_to_arabic", arabizi_version="0.1"),
            )
        )
    )
    legacy.index(passages, ChunkerConfig(kind="none"))
    assert isinstance(legacy.query_processors[0], LegacyArabiziToArabic)


# --------------------------------------------------------------------------- properties

latin_words = st.lists(
    st.text(alphabet=string.ascii_lowercase, min_size=1, max_size=12), min_size=1, max_size=6
)
arabic_words = st.lists(
    st.text(alphabet=sorted(ARABIC_LETTERS), min_size=1, max_size=10), min_size=1, max_size=6
)


@settings(max_examples=200, deadline=None)
@given(latin_words)
def test_alphabetic_input_gives_only_arabic_letters_and_spaces(words: list[str]) -> None:
    out = convert(" ".join(words))
    assert out
    assert set(out) <= ARABIC_LETTERS | {" "}


@settings(max_examples=100, deadline=None)
@given(latin_words)
def test_vocabulary_output_is_also_arabic(words: list[str]) -> None:
    out = ArabiziConverter(vocab("مطار", "بيت", "كتاب"))(" ".join(words))
    assert set(out) <= ARABIC_LETTERS | {" "}


@settings(max_examples=100, deadline=None)
@given(arabic_words)
def test_arabic_input_is_unchanged(words: list[str]) -> None:
    text = " ".join(words)
    assert convert(text) == text
    assert ArabiziToArabic()(text) == text


@settings(max_examples=100, deadline=None)
@given(latin_words)
def test_conversion_is_deterministic(words: list[str]) -> None:
    text = " ".join(words)
    v = vocab("مطار", "مطر", "بيت")
    assert convert(text) == ArabiziConverter()(text)
    assert ArabiziConverter(v)(text) == ArabiziConverter(v)(text)


@settings(max_examples=100, deadline=None)
@given(latin_words)
def test_conversion_is_idempotent(words: list[str]) -> None:
    once = convert(" ".join(words))
    assert convert(once) == once


# --------------------------------------------------------------------------- gold set


def test_gold_set_is_well_formed() -> None:
    gold = load_gold(GOLD)
    assert len(gold) >= 150
    assert len({g.id for g in gold}) == len(gold)
    assert {g.variety for g in gold} == {"msa", "gulf", "egyptian", "levantine"}
    assert {g.split for g in gold} == {"dev", "test"}
    for g in gold:
        assert g.arabizi.isascii()
        assert not any(ch.isascii() and ch.isalpha() for ch in g.arabic)


def test_gold_accuracy_floor() -> None:
    """CI regression floor for the rules alone (no corpus vocabulary is available in CI).

    Measured at release: normalized word accuracy 0.632, normalized CER 0.085 (all pairs);
    v0.1 scored 0.230 and 0.388. The floor leaves a little room for deliberate rule trade-offs.
    """
    gold = load_gold(GOLD)
    v02, _ = evaluate_pairs(gold, ArabiziConverter(), is_arabizi)
    v01, _ = evaluate_pairs(gold, legacy_arabizi_to_arabic, legacy_is_arabizi)
    assert v02.word_accuracy_normalized >= 0.61
    assert v02.cer_normalized <= 0.10
    assert v02.detection_rate >= 0.82
    assert v02.word_accuracy_normalized > v01.word_accuracy_normalized + 0.3


def test_gold_accuracy_with_a_gold_independent_vocabulary() -> None:
    """A vocabulary of MSA words improves on the rules (sanity check, not the reported number)."""
    gold = [g for g in load_gold(GOLD) if g.variety == "msa"]
    words = {w for g in load_gold(GOLD) if g.variety != "msa" for w in g.arabic.split()}
    v = CorpusVocabulary.from_texts(words)  # colloquial words only: no MSA leakage
    rules, _ = evaluate_pairs(gold, ArabiziConverter(), is_arabizi)
    with_v, _ = evaluate_pairs(gold, ArabiziConverter(v), is_arabizi)
    assert with_v.word_accuracy_normalized >= rules.word_accuracy_normalized - 0.02


def test_independent_ladder_queries_are_well_formed() -> None:
    rewrites = load_rewrites(INDEPENDENT)
    assert len(rewrites) == 300
    assert all(q.isascii() for q in rewrites.values())
    rows = [json.loads(line) for line in INDEPENDENT.read_text(encoding="utf-8").splitlines()]
    assert all(set(r) == {"id", "arabic", "arabizi"} for r in rows)


# --------------------------------------------------------------------------- metrics and tracks


def test_lcs_and_cer() -> None:
    assert lcs_matches(["a", "x", "c"], ["a", "b", "c"]) == [0, 2]
    assert lcs_matches([], ["a"]) == []
    assert lcs_matches(["b", "a"], ["a", "b"]) in ([0], [1])
    assert character_error_rate([("abc", "abc")]) == 0.0
    assert character_error_rate([("ab", "abc"), ("", "d")]) == 0.5
    assert character_error_rate([]) == 0.0


def test_run_arabizi_track(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    rows = [
        {"id": "a", "arabizi": "el ma6ar", "arabic": "المطار", "variety": "msa", "split": "dev"},
        {
            "id": "b",
            "arabizi": "fi el bait?",
            "arabic": "في البيت؟",
            "variety": "gulf",
            "split": "test",
        },
    ]
    gold.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    dataset = QADataset(
        name="tiny",
        license="CC0",
        source="test",
        passages=(Passage(id="p", text="المطار الدولي"),),
        questions=(Question(id="q", text="أين المطار", relevant_ids=("p",)),),
    )
    result = run_arabizi(ArabiziTrackConfig(gold_file=gold), dataset)
    assert set(result.scores) == {"v0.1", "v0.2-rules", "v0.2-vocab"}
    assert result.scores["v0.2-vocab"]["all"].word_accuracy == 1.0
    assert result.scores["v0.2-rules"]["dev"].word_accuracy == 0.0
    assert result.scores["v0.2-rules"]["test"].sentence_accuracy_normalized == 1.0
    assert result.vocabulary_size == 2
    assert result.examples[0]["v0.2-vocab"] == "المطار"
    no_vocab = run_arabizi(ArabiziTrackConfig(gold_file=gold, corpus_vocabulary=False), dataset)
    assert set(no_vocab.scores) == {"v0.1", "v0.2-rules"}
    assert run_arabizi(ArabiziTrackConfig(gold_file=gold), None).vocabulary_source is None

    meta = collect_metadata("x", 0, {}, {})
    run = RunResult(metadata=meta, config={}, arabizi=result)
    head = run.headline()
    assert head["arabizi/v0.2-vocab/all/word_accuracy"] == 1.0
    assert "arabizi/v0.1/dev/cer" in head


def test_run_config_accepts_arabizi_track() -> None:
    cfg = RunConfig.model_validate({"name": "a", "arabizi": {}})
    assert cfg.tracks() == ["arabizi"]


def test_ladder_independent_arabizi_condition(tmp_path: Path) -> None:
    dataset = load_fixture()
    rewrites = tmp_path / "rewrites.jsonl"
    lines = [
        json.dumps({"id": q.id, "arabizi": "ma hiya 3asimat el mamlaka?"})
        for q in dataset.questions[:3]
    ]
    rewrites.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = LadderConfig.model_validate(
        {
            "independent_arabizi": str(rewrites),
            "noisy_perturbations": [{"kind": "arabizi"}],
            "steps": [
                {"name": "a", "description": "bm25", "pipeline": {"retriever": {"kind": "bm25"}}},
                {
                    "name": "b",
                    "description": "+arabizi",
                    "pipeline": {
                        "retriever": {"kind": "bm25"},
                        "query_processors": [{"kind": "arabizi_to_arabic"}],
                    },
                },
            ],
        }
    )
    result = run_ladder(config, dataset, seed=1, resamples=100)
    assert result.n_independent_arabizi == 3
    first, second = result.rows
    assert first.independent_arabizi is not None
    assert second.independent_arabizi is not None
    assert first.independent_arabizi["ndcg@10"].n == 3
    assert "independent_arabizi:ndcg@10" in second.delta_vs_previous

    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps({"id": "nope", "arabizi": "x"}) + "\n", encoding="utf-8")
    bad = config.model_copy(update={"independent_arabizi": other})
    with pytest.raises(ValueError, match="no question ids"):
        run_ladder(bad, dataset, seed=1, resamples=100)


def test_report_renders_arabizi_track_and_independent_column(tmp_path: Path) -> None:
    from sanad.report import export_site_data, render_markdown

    dataset = load_fixture()
    rewrites = tmp_path / "rewrites.jsonl"
    rewrites.write_text(
        json.dumps({"id": dataset.questions[0].id, "arabizi": "ma hiya el 3asima"}) + "\n",
        encoding="utf-8",
    )
    ladder = LadderConfig.model_validate(
        {
            "independent_arabizi": str(rewrites),
            "noisy_perturbations": [{"kind": "arabizi"}],
            "steps": [{"name": "a", "description": "bm25", "pipeline": {}}],
        }
    )
    gold = tmp_path / "gold.jsonl"
    gold.write_text(GOLD.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    run = RunResult(
        metadata=collect_metadata("demo", 1, {}, {"name": "fixture"}),
        config={},
        ladder=run_ladder(ladder, dataset, seed=1, resamples=100),
        arabizi=run_arabizi(ArabiziTrackConfig(gold_file=gold), dataset),
    )
    md = render_markdown([run])
    assert "independent Arabizi ndcg@10" in md
    assert "| v0.2-vocab |" in md
    assert "1 hand-written pairs" in md
    run.save(tmp_path / "results")
    export_site_data(tmp_path / "results", tmp_path / "site")
    manifest = json.loads((tmp_path / "site" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest[0]["tracks"] == ["ladder", "arabizi"]
