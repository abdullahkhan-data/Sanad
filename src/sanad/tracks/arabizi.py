"""Arabizi conversion accuracy on a hand-written gold set (``data/arabizi_gold.jsonl``).

The gold pairs were written by hand in the spellings people type, not produced by Sanad's forward
transliterator, so this measures the converter without the round-trip bias of the robustness
perturbations. Three systems are compared: the v0.1 rules, the v0.2 rules alone and the v0.2
rules with a vocabulary from the run's corpus.

Metrics, all on punctuation-stripped text:

* **word accuracy**: share of reference words reproduced exactly, in order (longest common
  subsequence of words), strict and after Arabic normalization (alef, ة/ه, ى/ي, as retrieval sees);
* **open-class word accuracy**: the same, excluding reference words that are closed-class lexicon
  entries (pronouns, prepositions, question words), which the converter spells from a fixed table;
* **CER**: character edit distance divided by reference length, micro-averaged;
* **detection rate**: share of gold queries that :func:`~sanad.pipeline.arabizi.is_arabizi`
  (v0.2) or the v0.1 detector recognises as Arabizi.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from sanad.data.schema import QADataset
from sanad.normalize import ArabicNormalizer
from sanad.pipeline.arabizi import (
    LEXICON,
    ArabiziConverter,
    CorpusVocabulary,
    is_arabizi,
    legacy_arabizi_to_arabic,
)
from sanad.pipeline.query import legacy_is_arabizi

__all__ = [
    "ArabiziScores",
    "GoldPair",
    "character_error_rate",
    "evaluate_pairs",
    "lcs_matches",
    "load_gold",
    "run_arabizi",
]

_PUNCT_RE = re.compile(r"[?.,!;:\"'()«»؟،؛]")
_NORM = ArabicNormalizer()
_CLOSED_CLASS = frozenset(_NORM(v) for v in LEXICON.values() if " " not in v)


class GoldPair(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    arabizi: str
    arabic: str
    variety: str
    split: str


class ArabiziScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_pairs: int
    n_words: int
    word_accuracy: float
    word_accuracy_normalized: float
    open_class_accuracy_normalized: float
    sentence_accuracy_normalized: float
    cer: float
    cer_normalized: float
    detection_rate: float


def load_gold(path: str | Path) -> list[GoldPair]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [GoldPair.model_validate(json.loads(line)) for line in lines if line.strip()]


def _clean(text: str) -> str:
    return " ".join(_PUNCT_RE.sub(" ", text).split())


def lcs_matches(hyp: Sequence[str], ref: Sequence[str]) -> list[int]:
    """Indices of ``ref`` items matched by a longest common subsequence with ``hyp``."""
    n, m = len(hyp), len(ref)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            table[i][j] = (
                table[i + 1][j + 1] + 1
                if hyp[i] == ref[j]
                else max(table[i + 1][j], table[i][j + 1])
            )
    matched, i, j = [], 0, 0
    while i < n and j < m:
        if hyp[i] == ref[j]:
            matched.append(j)
            i, j = i + 1, j + 1
        elif table[i + 1][j] >= table[i][j + 1]:
            i += 1
        else:
            j += 1
    return matched


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def character_error_rate(pairs: Iterable[tuple[str, str]]) -> float:
    """Micro-averaged CER over ``(hypothesis, reference)`` pairs."""
    dist = total = 0
    for hyp, ref in pairs:
        dist += _edit_distance(hyp, ref)
        total += len(ref)
    return dist / total if total else 0.0


def evaluate_pairs(
    pairs: Sequence[GoldPair],
    convert: Callable[[str], str],
    detect: Callable[[str], bool],
) -> tuple[ArabiziScores, list[str]]:
    """Score one system on ``pairs``; also returns its outputs."""
    outputs = [convert(p.arabizi) for p in pairs]
    words = matched = matched_norm = open_words = open_matched = exact = 0
    strict_pairs, norm_pairs = [], []
    for pair, out in zip(pairs, outputs, strict=True):
        hyp, ref = _clean(out), _clean(pair.arabic)
        hyp_n, ref_n = _NORM(hyp), _NORM(ref)
        strict_pairs.append((hyp, ref))
        norm_pairs.append((hyp_n, ref_n))
        ref_words, ref_words_n = ref.split(), ref_n.split()
        words += len(ref_words)
        matched += len(lcs_matches(hyp.split(), ref_words))
        hits = set(lcs_matches(hyp_n.split(), ref_words_n))
        matched_norm += len(hits)
        exact += hyp_n == ref_n
        for j, w in enumerate(ref_words_n):
            if w not in _CLOSED_CLASS:
                open_words += 1
                open_matched += j in hits
    n = len(pairs)
    scores = ArabiziScores(
        n_pairs=n,
        n_words=words,
        word_accuracy=round(matched / words, 4) if words else 0.0,
        word_accuracy_normalized=round(matched_norm / words, 4) if words else 0.0,
        open_class_accuracy_normalized=round(open_matched / open_words, 4) if open_words else 0.0,
        sentence_accuracy_normalized=round(exact / n, 4) if n else 0.0,
        cer=round(character_error_rate(strict_pairs), 4),
        cer_normalized=round(character_error_rate(norm_pairs), 4),
        detection_rate=round(sum(detect(p.arabizi) for p in pairs) / n, 4) if n else 0.0,
    )
    return scores, outputs


class ArabiziTrackConfig(BaseModel):
    """Score Arabizi→Arabic conversion on a hand-written gold set."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gold_file: Path = Path("data/arabizi_gold.jsonl")
    corpus_vocabulary: bool = True
    """Also score v0.2 with a vocabulary built from the run dataset's passages."""


class ArabiziResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gold_file: str
    n_pairs: int
    vocabulary_source: str | None
    vocabulary_size: int
    scores: dict[str, dict[str, ArabiziScores]]
    """System -> split (``dev``, ``test``, ``all``) -> scores."""
    by_variety: dict[str, dict[str, ArabiziScores]]
    """System -> variety (``msa``, ``gulf``, ``egyptian``, ``levantine``) -> scores, all splits."""
    examples: list[dict[str, str]] = Field(default_factory=list)


def run_arabizi(config: ArabiziTrackConfig, dataset: QADataset | None) -> ArabiziResult:
    gold = load_gold(config.gold_file)
    systems: dict[str, tuple[Callable[[str], str], Callable[[str], bool]]] = {
        "v0.1": (legacy_arabizi_to_arabic, legacy_is_arabizi),
        "v0.2-rules": (ArabiziConverter(), is_arabizi),
    }
    vocab_source, vocab_size = None, 0
    if config.corpus_vocabulary and dataset is not None:
        vocab = CorpusVocabulary.from_texts(f"{p.title} {p.text}" for p in dataset.passages)
        systems["v0.2-vocab"] = (ArabiziConverter(vocab), is_arabizi)
        vocab_source, vocab_size = dataset.name, len(vocab)
    groups = {
        "dev": [p for p in gold if p.split == "dev"],
        "test": [p for p in gold if p.split == "test"],
        "all": gold,
    }
    varieties = sorted({p.variety for p in gold})
    scores: dict[str, dict[str, ArabiziScores]] = {}
    by_variety: dict[str, dict[str, ArabiziScores]] = {}
    outputs: dict[str, list[str]] = {}
    for name, (convert, detect) in systems.items():
        scores[name] = {g: evaluate_pairs(ps, convert, detect)[0] for g, ps in groups.items()}
        by_variety[name] = {
            v: evaluate_pairs([p for p in gold if p.variety == v], convert, detect)[0]
            for v in varieties
        }
        outputs[name] = [convert(p.arabizi) for p in gold]
    examples = [
        {
            "id": p.id,
            "variety": p.variety,
            "split": p.split,
            "arabizi": p.arabizi,
            "gold": p.arabic,
            **{name: outs[i] for name, outs in outputs.items()},
        }
        for i, p in enumerate(gold)
    ]
    return ArabiziResult(
        gold_file=config.gold_file.as_posix(),
        n_pairs=len(gold),
        vocabulary_source=vocab_source,
        vocabulary_size=vocab_size,
        scores=scores,
        by_variety=by_variety,
        examples=examples,
    )
