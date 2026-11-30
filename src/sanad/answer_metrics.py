"""Answer-quality metrics (SQuAD-style token F1) with Arabic-aware tokenization."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from sanad.analysis import Analyzer, AnalyzerConfig

__all__ = ["token_f1"]

_ANALYZER = Analyzer(AnalyzerConfig(strip_definite_article=True, remove_stopwords=True))


def _f1(pred: list[str], gold: list[str]) -> float:
    common = sum((Counter(pred) & Counter(gold)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(gold)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, references: Sequence[str]) -> float:
    """Best token-overlap F1 of ``prediction`` against any reference answer.

    Text is normalized, stopwords and the definite article are removed before matching, the
    usual adaptation of the SQuAD metric to Arabic. Returns 0.0 when there are no references.
    """
    pred = _ANALYZER(prediction)
    scores = [_f1(pred, gold) for ref in references if (gold := _ANALYZER(ref))]
    if not pred:
        return 0.0
    return max(scores, default=0.0)
