"""Configurable Arabic orthographic normalization.

Arabic text that means the same thing can be spelled many ways: hamza-carrying alef variants
(أ إ آ ٱ), final yaa vs. alef maqsura (ي / ى), taa marbuta vs. haa (ة / ه), optional short-vowel
diacritics (tashkeel), decorative elongation (tatweel ـ) and two families of digits. Lexical
retrievers treat every variant as a different token, so normalization is the first lever for
Arabic retrieval quality. Each rule here can be switched on or off so its effect can be measured.

The same rules are ported to JavaScript in ``site/assets/sanad-core.js``; a parity test keeps the
two implementations in sync.
"""

from __future__ import annotations

import re
import unicodedata
from functools import cached_property

from pydantic import BaseModel, ConfigDict

__all__ = [
    "DIACRITICS",
    "TATWEEL",
    "ArabicNormalizer",
    "NormalizationConfig",
    "strip_diacritics",
]

#: Arabic combining marks: harakat, tanween, shadda, sukun, superscript alef and Quranic marks.
DIACRITICS: frozenset[str] = frozenset(
    chr(cp)
    for start, end in (
        (0x0610, 0x061A),
        (0x064B, 0x065F),
        (0x0670, 0x0670),
        (0x06D6, 0x06DC),
        (0x06DF, 0x06E8),
        (0x06EA, 0x06ED),
    )
    for cp in range(start, end + 1)
)

TATWEEL = "ـ"
_ALEF_VARIANTS = "آأإٱ"  # آ أ إ ٱ
_ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
_EXTENDED_ARABIC_INDIC_DIGITS = "۰۱۲۳۴۵۶۷۸۹"  # Persian / Urdu forms
_WHITESPACE_RE = re.compile(r"\s+")


class NormalizationConfig(BaseModel):
    """Which normalization rules to apply. Defaults follow common Arabic IR practice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    unicode_nfkc: bool = True
    """Fold presentation forms (e.g. the ligature ﻻ) and full-width characters."""
    strip_diacritics: bool = True
    strip_tatweel: bool = True
    unify_alef: bool = True
    """Map أ إ آ ٱ to bare alef ا."""
    alef_maqsura_to_yaa: bool = True
    """Map ى to ي."""
    taa_marbuta_to_haa: bool = True
    """Map ة to ه."""
    unify_hamza_carriers: bool = False
    """Map ؤ to و and ئ to ي. Off by default because it merges more distinct words."""
    digits_to_ascii: bool = True
    """Map Arabic-Indic and extended Arabic-Indic digits to 0-9."""
    lowercase_latin: bool = True
    """Lowercase Latin letters so Arabizi and code-switched text match case-insensitively."""

    @classmethod
    def none(cls) -> NormalizationConfig:
        """A configuration that leaves text unchanged apart from whitespace collapsing."""
        return cls(
            unicode_nfkc=False,
            strip_diacritics=False,
            strip_tatweel=False,
            unify_alef=False,
            alef_maqsura_to_yaa=False,
            taa_marbuta_to_haa=False,
            unify_hamza_carriers=False,
            digits_to_ascii=False,
            lowercase_latin=False,
        )


class ArabicNormalizer:
    """Apply a :class:`NormalizationConfig` to text.

    The character-level rules are compiled into a single :meth:`str.translate` table, so
    normalizing is one pass over the string regardless of how many rules are enabled.

    >>> ArabicNormalizer()("إِلَى الْمَدْرَسَةِ")
    'الي المدرسه'
    """

    def __init__(self, config: NormalizationConfig | None = None) -> None:
        self.config = config or NormalizationConfig()

    @cached_property
    def _table(self) -> dict[int, str | None]:
        cfg = self.config
        table: dict[int, str | None] = {}
        if cfg.strip_diacritics:
            table.update(dict.fromkeys(map(ord, DIACRITICS)))
        if cfg.strip_tatweel:
            table[ord(TATWEEL)] = None
        if cfg.unify_alef:
            table.update({ord(ch): "ا" for ch in _ALEF_VARIANTS})
        if cfg.alef_maqsura_to_yaa:
            table[ord("ى")] = "ي"
        if cfg.taa_marbuta_to_haa:
            table[ord("ة")] = "ه"
        if cfg.unify_hamza_carriers:
            table[ord("ؤ")] = "و"
            table[ord("ئ")] = "ي"
        if cfg.digits_to_ascii:
            for digits in (_ARABIC_INDIC_DIGITS, _EXTENDED_ARABIC_INDIC_DIGITS):
                table.update({ord(d): str(i) for i, d in enumerate(digits)})
        return table

    def __call__(self, text: str) -> str:
        if self.config.unicode_nfkc:
            text = unicodedata.normalize("NFKC", text)
        text = text.translate(self._table)
        if self.config.lowercase_latin:
            text = text.lower()
        return _WHITESPACE_RE.sub(" ", text).strip()

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.config!r})"


def strip_diacritics(text: str) -> str:
    """Remove Arabic diacritics only, leaving every other character untouched."""
    return "".join(ch for ch in text if ch not in DIACRITICS)
