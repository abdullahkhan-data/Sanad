"""Synthetic dialect rewriting via a small curated lexicon.

Real dialectal questions differ from MSA in vocabulary, morphology and word order. This module
only swaps high-frequency function words and question words (ماذا to شو, أين to وين, ...) for
their Gulf, Egyptian or Levantine equivalents. That is enough to probe whether a retriever
depends on exact MSA question words, but the output is **synthetic**. It is not natural
dialectal Arabic and has not been validated by native-speaker annotators.
"""

from __future__ import annotations

from typing import Literal, get_args

from sanad.normalize import ArabicNormalizer

__all__ = ["DIALECT_LEXICON", "SENTENCE_INITIAL", "Dialect", "to_dialect"]

Dialect = Literal["gulf", "egyptian", "levantine"]
DIALECTS: tuple[Dialect, ...] = get_args(Dialect)

#: MSA word or phrase -> (Gulf, Egyptian, Levantine). An empty string drops the word.
DIALECT_LEXICON: dict[str, tuple[str, str, str]] = {
    # question words and phrases
    "ما هو": ("شنو", "إيه هو", "شو هو"),
    "ما هي": ("شنو", "إيه هي", "شو هي"),
    "من هو": ("منو", "مين هو", "مين هو"),
    "من هي": ("منو", "مين هي", "مين هي"),
    "ماذا": ("شنو", "إيه", "شو"),
    "لماذا": ("ليش", "ليه", "ليش"),
    "كيف": ("شلون", "إزاي", "كيف"),
    "أين": ("وين", "فين", "وين"),
    "متى": ("متى", "إمتى", "إيمتى"),
    "كم": ("كم", "كام", "قديش"),
    "هل": ("", "", ""),
    # common function words
    "الذي": ("اللي", "اللي", "اللي"),
    "التي": ("اللي", "اللي", "اللي"),
    "الذين": ("اللي", "اللي", "اللي"),
    "هذا": ("هذا", "ده", "هاد"),
    "هذه": ("هذي", "دي", "هاي"),
    "ليس": ("مو", "مش", "مش"),
    "لا يوجد": ("ما فيه", "مفيش", "ما في"),
    "يوجد": ("فيه", "فيه", "في"),
    "الآن": ("الحين", "دلوقتي", "هلق"),
    "أيضا": ("بعد", "كمان", "كمان"),
    "جدا": ("وايد", "أوي", "كتير"),
    "كثير": ("وايد", "كتير", "كتير"),
    "يريد": ("يبي", "عايز", "بدو"),
    "أريد": ("أبي", "عايز", "بدي"),
    "شيء": ("شي", "حاجة", "شي"),
    "نعم": ("إي", "أيوه", "إي"),
}

#: Question-initial "ما" means "what"; elsewhere it is often negation, so only rewrite it first.
SENTENCE_INITIAL: dict[str, tuple[str, str, str]] = {"ما": ("شنو", "إيه", "شو")}

_TRAILING_PUNCT = "؟?،,.!:؛"
_normalize = ArabicNormalizer()
_LEXICON_NORM = {_normalize(k): v for k, v in DIALECT_LEXICON.items()}
_INITIAL_NORM = {_normalize(k): v for k, v in SENTENCE_INITIAL.items()}
_MAX_PHRASE = max(len(k.split()) for k in DIALECT_LEXICON)


def to_dialect(text: str, dialect: Dialect) -> str:
    """Rewrite MSA function and question words into a dialect, longest phrase first.

    Matching is done on normalized forms, so spelling variants (أين / اين) match; the original
    punctuation attached to a replaced word is kept.
    """
    col = DIALECTS.index(dialect)
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        for size in range(min(_MAX_PHRASE, len(words) - i), 0, -1):
            chunk = words[i : i + size]
            trailing = chunk[-1][len(chunk[-1].rstrip(_TRAILING_PUNCT)) :]
            key = _normalize(" ".join(chunk).rstrip(_TRAILING_PUNCT))
            entry = _LEXICON_NORM.get(key) or (_INITIAL_NORM.get(key) if i == 0 else None)
            if entry is not None:
                replacement = entry[col] + trailing
                if replacement:
                    out.append(replacement)
                i += size
                break
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)
