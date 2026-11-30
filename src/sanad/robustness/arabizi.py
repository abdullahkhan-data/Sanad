"""Approximate Arabic-script to Arabizi (Latin chat alphabet) transliteration.

Arabizi writes Arabic with Latin letters and digits that look like missing sounds (3 for ع,
7 for ح, 2 for ء). There is no standard spelling, so several letters have alternative renderings
and the choice is drawn from a seeded RNG. Short vowels are not written in Arabic script and are
not invented here, so output reads more consonant-heavy than human Arabizi. Results measure how a
system copes with Latin-script Arabic, not with any particular writer's style.
"""

from __future__ import annotations

import random

from sanad.normalize import strip_diacritics

__all__ = ["ARABIZI_MAP", "to_arabizi"]

#: Each Arabic letter maps to one or more common Arabizi renderings.
ARABIZI_MAP: dict[str, tuple[str, ...]] = {
    "ا": ("a",), "أ": ("a", "2"), "إ": ("e", "i"), "آ": ("aa",), "ٱ": ("a",), "ء": ("2",),
    "ؤ": ("2",), "ئ": ("2",), "ب": ("b",), "ت": ("t",), "ث": ("th", "s"), "ج": ("j", "g"),
    "ح": ("7",), "خ": ("kh", "5"), "د": ("d",), "ذ": ("th", "z", "dh"), "ر": ("r",),
    "ز": ("z",), "س": ("s",), "ش": ("sh", "ch"), "ص": ("s", "9"), "ض": ("d", "9'"),
    "ط": ("t", "6"), "ظ": ("z", "6'"), "ع": ("3",), "غ": ("gh", "3'"), "ف": ("f",),
    "ق": ("q", "2", "8"), "ك": ("k",), "ل": ("l",), "م": ("m",), "ن": ("n",), "ه": ("h",),
    "ة": ("a", "ah", "e"), "و": ("w",), "ي": ("y",), "ى": ("a",),
    "؟": ("?",), "،": (",",), "؛": (";",),
}  # fmt: skip

_LONG_VOWEL_IN_WORD: dict[str, tuple[str, ...]] = {"و": ("o", "u", "ou"), "ي": ("i", "ee", "y")}
_ARTICLE_RENDERINGS = ("el", "al", "il")
_ARABIC_DIGITS = {d: str(i) for i, d in enumerate("٠١٢٣٤٥٦٧٨٩")}


def _word_to_arabizi(word: str, rng: random.Random) -> str:
    out: list[str] = []
    rest = word
    if rest.startswith("ال") and len(rest) > 3:
        out.append(rng.choice(_ARTICLE_RENDERINGS))
        rest = rest[2:]
    for i, ch in enumerate(rest):
        options = _LONG_VOWEL_IN_WORD.get(ch) if i > 0 else None
        options = options or ARABIZI_MAP.get(ch)
        if options is None:
            out.append(_ARABIC_DIGITS.get(ch, ch))
        else:
            out.append(rng.choice(options))
    return "".join(out)


def to_arabizi(text: str, rng: random.Random) -> str:
    """Transliterate Arabic-script text to Arabizi. Latin text and digits pass through."""
    words = strip_diacritics(text).replace("ـ", "").split(" ")
    return " ".join(_word_to_arabizi(w, rng) for w in words)
