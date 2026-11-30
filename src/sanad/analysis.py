"""Text analysis for lexical retrieval: normalize, tokenize, optionally light-stem.

The tokenizer keeps Arabic combining marks and tatweel inside tokens, so turning normalization
off does not split a diacritized word into fragments. That keeps "no normalization" ablations
honest: they measure spelling variation, not a tokenizer artifact.
"""

from __future__ import annotations

import re
from functools import cached_property

from pydantic import BaseModel, ConfigDict, Field

from sanad.normalize import DIACRITICS, TATWEEL, ArabicNormalizer, NormalizationConfig

__all__ = ["DEFINITE_ARTICLE_PREFIXES", "STOPWORDS", "Analyzer", "AnalyzerConfig", "tokenize"]

_MARKS = "".join(sorted(DIACRITICS | {TATWEEL}))
_TOKEN_RE = re.compile(rf"(?:[^\W_]|[{re.escape(_MARKS)}])+")

#: Definite-article prefixes, longest first so "وال" wins over "ال".
DEFINITE_ARTICLE_PREFIXES: tuple[str, ...] = ("وال", "بال", "كال", "فال", "لل", "ال")
_MIN_STEM_LENGTH = 2

#: A small list of high-frequency Arabic function words (MSA plus common question words).
STOPWORDS: tuple[str, ...] = (
    "في", "من", "على", "إلى", "عن", "مع", "هو", "هي", "هم", "هذا", "هذه", "ذلك", "تلك",
    "التي", "الذي", "الذين", "ما", "ماذا", "متى", "أين", "كيف", "لماذا", "هل", "كم", "و",
    "أو", "ثم", "قد", "كان", "كانت", "لم", "لن", "إن", "أن", "لا", "بين", "عند", "كل",
)  # fmt: skip


def tokenize(text: str) -> list[str]:
    """Split text into word tokens (letters, digits and Arabic combining marks)."""
    return _TOKEN_RE.findall(text)


class AnalyzerConfig(BaseModel):
    """How raw text becomes index terms."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    normalization: NormalizationConfig = Field(default_factory=NormalizationConfig)
    strip_definite_article: bool = True
    """Remove a leading ال (and و/ب/ك/ف + ال, لل) when at least two letters remain."""
    remove_stopwords: bool = False


class Analyzer:
    """Turn text into a list of index terms according to an :class:`AnalyzerConfig`."""

    def __init__(self, config: AnalyzerConfig | None = None) -> None:
        self.config = config or AnalyzerConfig()
        self.normalizer = ArabicNormalizer(self.config.normalization)

    @cached_property
    def stopwords(self) -> frozenset[str]:
        """Stopwords passed through the same normalization and stemming as the text."""
        if not self.config.remove_stopwords:
            return frozenset()
        return frozenset(self._stem(self.normalizer(w)) for w in STOPWORDS)

    def _stem(self, token: str) -> str:
        if not self.config.strip_definite_article:
            return token
        for prefix in DEFINITE_ARTICLE_PREFIXES:
            if token.startswith(prefix) and len(token) - len(prefix) >= _MIN_STEM_LENGTH:
                return token[len(prefix) :]
        return token

    def __call__(self, text: str) -> list[str]:
        terms = (self._stem(t) for t in tokenize(self.normalizer(text)))
        stop = self.stopwords
        return [t for t in terms if t not in stop] if stop else list(terms)
