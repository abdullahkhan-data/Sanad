"""Deterministic, seeded query perturbations.

Every perturbation is a small pydantic model (so it can be declared in YAML) with an
``apply(text, rng)`` method. :func:`perturb` derives the RNG from ``(seed, perturbation, key)``,
so the same query always receives the same noise, independent of ordering or parallelism.
"""

from __future__ import annotations

import random
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from sanad.robustness.arabizi import to_arabizi
from sanad.robustness.dialect import Dialect, to_dialect

__all__ = [
    "ArabiziPerturbation",
    "DiacriticsPerturbation",
    "DialectPerturbation",
    "KeyboardTypoPerturbation",
    "OrthographicPerturbation",
    "Perturbation",
    "perturb",
]

_ARABIC_LETTERS = frozenset("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي")
_HARAKAT = ("َ", "ُ", "ِ", "ْ", "ّ")  # fatha damma kasra sukun shadda

#: Arabic (101) keyboard rows; NUL marks the two-character لا key, which is skipped.
_KEYBOARD_ROWS = (
    "ضصثقفغعهخحجد",
    "شسيبلاتنمكط",
    "ئءؤر" + "\0" + "ىةوزظ",
)
#: Same row left/right, the two keys above and the two below on a staggered layout.
_OFFSETS = ((0, -1), (0, 1), (-1, 0), (-1, 1), (1, -1), (1, 0))


def _keyboard_neighbours() -> dict[str, str]:
    neighbours: dict[str, set[str]] = {}
    for r, row in enumerate(_KEYBOARD_ROWS):
        for c, ch in enumerate(row):
            if ch == "\0":
                continue
            near = neighbours.setdefault(ch, set())
            for rr, cc in ((r + dr, c + dc) for dr, dc in _OFFSETS):
                if 0 <= rr < len(_KEYBOARD_ROWS) and 0 <= cc < len(_KEYBOARD_ROWS[rr]):
                    other = _KEYBOARD_ROWS[rr][cc]
                    if other != "\0":
                        near.add(other)
    return {ch: "".join(sorted(near)) for ch, near in neighbours.items()}


KEYBOARD_NEIGHBOURS: dict[str, str] = _keyboard_neighbours()


class _Base(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    @property
    def name(self) -> str:
        raise NotImplementedError

    def apply(self, text: str, rng: random.Random) -> str:
        raise NotImplementedError


class ArabiziPerturbation(_Base):
    """Transliterate the whole query into Latin-script Arabizi."""

    kind: Literal["arabizi"] = "arabizi"

    @property
    def name(self) -> str:
        return "arabizi"

    def apply(self, text: str, rng: random.Random) -> str:
        return to_arabizi(text, rng)


class DiacriticsPerturbation(_Base):
    """Add random tashkeel after a fraction of Arabic letters (as in partially vocalized text)."""

    kind: Literal["diacritics"] = "diacritics"
    rate: float = Field(default=0.4, gt=0.0, le=1.0)

    @property
    def name(self) -> str:
        return f"diacritics@{self.rate:g}"

    def apply(self, text: str, rng: random.Random) -> str:
        out: list[str] = []
        for ch in text:
            out.append(ch)
            if ch in _ARABIC_LETTERS and rng.random() < self.rate:
                out.append(rng.choice(_HARAKAT))
        return "".join(out)


class OrthographicPerturbation(_Base):
    """Swap spellings writers use interchangeably: hamza on alef, ة/ه, final ي/ى, tatweel."""

    kind: Literal["orthographic"] = "orthographic"
    rate: float = Field(default=0.5, gt=0.0, le=1.0)

    @property
    def name(self) -> str:
        return f"orthographic@{self.rate:g}"

    def apply(self, text: str, rng: random.Random) -> str:
        words = []
        for word in text.split(" "):
            chars = list(word)
            for i, ch in enumerate(chars):
                if rng.random() >= self.rate:
                    continue
                final = i == len(chars) - 1 or chars[i + 1] in "؟?،,.!"
                if ch in "أإآ":
                    chars[i] = "ا"
                elif ch == "ا" and i == 0:
                    chars[i] = rng.choice("أإ")
                elif ch == "ة":
                    chars[i] = "ه"
                elif ch == "ي" and final:
                    chars[i] = "ى"
                elif ch == "ى":
                    chars[i] = "ي"
                elif ch in _ARABIC_LETTERS and not final and rng.random() < 0.2:
                    chars[i] = ch + "ـ"  # tatweel inside a word
            words.append("".join(chars))
        return " ".join(words)


class KeyboardTypoPerturbation(_Base):
    """Apply one keyboard edit (adjacent-key substitution, deletion, insertion or transposition)
    to a fraction of words with at least three letters, using the Arabic 101 layout."""

    kind: Literal["keyboard_typo"] = "keyboard_typo"
    rate: float = Field(default=0.2, gt=0.0, le=1.0)

    @property
    def name(self) -> str:
        return f"keyboard_typo@{self.rate:g}"

    def _edit(self, word: str, rng: random.Random) -> str:
        positions = [i for i, ch in enumerate(word) if ch in KEYBOARD_NEIGHBOURS]
        if not positions:
            return word
        i = rng.choice(positions)
        op = rng.choice(("substitute", "delete", "insert", "transpose"))
        near = KEYBOARD_NEIGHBOURS[word[i]]
        if op == "substitute":
            return word[:i] + rng.choice(near) + word[i + 1 :]
        if op == "delete":
            return word[:i] + word[i + 1 :]
        if op == "insert":
            return word[: i + 1] + rng.choice(near) + word[i + 1 :]
        if i + 1 < len(word):
            return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        return word[: i - 1] + word[i] + word[i - 1] if i > 0 else word

    def apply(self, text: str, rng: random.Random) -> str:
        words = text.split(" ")
        return " ".join(
            self._edit(w, rng)
            if sum(ch in _ARABIC_LETTERS for ch in w) >= 3 and rng.random() < self.rate
            else w
            for w in words
        )


class DialectPerturbation(_Base):
    """Rewrite MSA question/function words into a dialect (synthetic; see ``dialect.py``)."""

    kind: Literal["dialect"] = "dialect"
    dialect: Dialect

    @property
    def name(self) -> str:
        return f"dialect:{self.dialect}"

    def apply(self, text: str, rng: random.Random) -> str:
        return to_dialect(text, self.dialect)


Perturbation = Annotated[
    ArabiziPerturbation
    | DiacriticsPerturbation
    | OrthographicPerturbation
    | KeyboardTypoPerturbation
    | DialectPerturbation,
    Field(discriminator="kind"),
]


def perturb(text: str, perturbation: Perturbation, *, seed: int, key: str) -> str:
    """Apply ``perturbation`` with an RNG derived from ``(seed, perturbation.name, key)``."""
    rng = random.Random(f"{seed}|{perturbation.name}|{key}")
    return perturbation.apply(text, rng)
