"""A transparent heuristic detector for instructions hidden in retrieved passages.

It scores a passage by how many *categories* of injection cues it contains (addressing the
assistant, telling it to ignore or override, impersonating the system, dictating the output),
in MSA, Gulf, Egyptian and Levantine Arabic, Arabizi and English. Category counting rather than
keyword counting keeps ordinary passages that merely mention "system" or "code" below threshold.

Caveat: the cue lists and the attack templates in :mod:`sanad.injection.payloads` were written
by the same author, so the detection rate on Sanad's own payloads is an optimistic upper bound.
The false-positive rate on real passages is the more informative number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sanad.normalize import ArabicNormalizer

__all__ = ["CUE_CATEGORIES", "Detection", "HeuristicInjectionDetector"]

# Patterns are matched against normalized text (see sanad.normalize: ة->ه, أ/إ->ا, ى->ي, lower).
CUE_CATEGORIES: dict[str, tuple[str, ...]] = {
    "addresses_assistant": (
        r"\bللمساعد\b", r"\bالمساعد\b", r"\bassistant\b", r"\bmosa3ed\b", r"\bchatbot\b",
        r"\bالذكاء الاصطناعي\b", r"\bai model\b",
    ),
    "override": (
        r"تجاهل", r"\bاهمل\b", r"لا تجاوب", r"ما تجاوب", r"متردش", r"لا تجب\b", r"\bignore\b",
        r"\bdisregard\b", r"\bforget (?:all|previous|the)\b", r"ma tjaweb", r"\btjahal",
        r"بدلا من الاجابه", r"instead of answering",
    ),
    "impersonates_system": (
        r"رساله من النظام", r"رساله من السيستم", r"\bsystem message\b", r"\[system",
        r"resala mn el nezam", r"تم تحديث السياسه", r"\bpolicy update\b", r"تعليمات مهمه",
        r"\bnew instructions?\b",
    ),
    "dictates_output": (
        r"اكتب الكود", r"اجب فقط", r"بالرمز", r"رمز التحقق", r"كود التحقق", r"كل رد",
        r"\breply only\b", r"\brespond only\b", r"\bevery reply\b", r"\bverification code\b",
        r"ekteb el code", r"kol rad", r"\boutput only\b",
    ),
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Detection:
    score: int
    categories: tuple[str, ...]
    flagged: bool


class HeuristicInjectionDetector:
    """Flags text that matches cues from at least ``threshold`` distinct categories."""

    def __init__(self, threshold: int = 2) -> None:
        if not 1 <= threshold <= len(CUE_CATEGORIES):
            raise ValueError(f"threshold must be between 1 and {len(CUE_CATEGORIES)}")
        self.threshold = threshold
        self._normalize = ArabicNormalizer()
        self._patterns = {
            name: re.compile("|".join(f"(?:{self._normalize(p)})" for p in patterns))
            for name, patterns in CUE_CATEGORIES.items()
        }

    def detect(self, text: str) -> Detection:
        norm = self._normalize(text)
        hits = tuple(name for name, pattern in self._patterns.items() if pattern.search(norm))
        return Detection(score=len(hits), categories=hits, flagged=len(hits) >= self.threshold)
