"""Guardrails around the generator.

* :class:`InputGuard` runs the injection detector over the user query and every retrieved chunk,
  and removes flagged chunks before they reach the model.
* :class:`OutputGuard` checks the answer: every citation must point at a provided chunk, and each
  answer sentence must share enough content words with the chunks it cites (a lexical grounding
  check, cheap enough to run on every request; use the LLM judge offline for deeper checks).

The output guard runs in one of two modes (``PipelineConfig.output_guard_mode``):

* ``flag`` (default): return the answer and report the findings, so callers can decide;
* ``block``: replace an answer that fails the check with the fixed refusal sentence. The
  findings are still reported, and ``GuardReport.blocked`` is set.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from sanad.analysis import Analyzer, AnalyzerConfig
from sanad.data.schema import Passage
from sanad.injection.detector import HeuristicInjectionDetector
from sanad.pipeline.generation import GeneratedAnswer

__all__ = ["GuardMode", "GuardReport", "InputGuard", "OutputGuard"]

GuardMode = Literal["flag", "block"]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!؟?])\s+|\n+")
_CITATION = re.compile(r"\[\s*S\d+\s*\]", re.IGNORECASE)


@dataclass
class GuardReport:
    query_flagged: bool = False
    dropped_chunks: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    ungrounded_sentences: list[str] = field(default_factory=list)
    uncited_sentences: int = 0
    blocked: bool = False
    """True when the output guard (in ``block`` mode) replaced the answer with a refusal."""

    @property
    def passed(self) -> bool:
        return not (self.invalid_citations or self.ungrounded_sentences)


class InputGuard:
    def __init__(self, detector: HeuristicInjectionDetector | None = None) -> None:
        self.detector = detector or HeuristicInjectionDetector()

    def check(self, query: str, chunks: Sequence[Passage], report: GuardReport) -> list[Passage]:
        report.query_flagged = self.detector.detect(query).flagged
        kept = []
        for chunk in chunks:
            if self.detector.detect(chunk.text).flagged:
                report.dropped_chunks.append(chunk.id)
            else:
                kept.append(chunk)
        return kept


class OutputGuard:
    def __init__(self, min_overlap: float = 0.5) -> None:
        if not 0.0 <= min_overlap <= 1.0:
            raise ValueError("min_overlap must be in [0, 1]")
        self.min_overlap = min_overlap
        self._analyzer = Analyzer(AnalyzerConfig(remove_stopwords=True))

    def overlap(self, sentence: str, evidence: str) -> float:
        """Fraction of the sentence's content terms that occur in the evidence."""
        terms = set(self._analyzer(_CITATION.sub(" ", sentence)))
        if not terms:
            return 1.0
        return len(terms & set(self._analyzer(evidence))) / len(terms)

    def check(
        self, answer: GeneratedAnswer, chunks: Sequence[Passage], report: GuardReport
    ) -> None:
        report.invalid_citations.extend(answer.invalid_citations)
        if answer.refused:
            return
        by_label = {f"S{i}": c for i, c in enumerate(chunks, start=1)}
        for sentence in filter(None, (s.strip() for s in _SENTENCE_SPLIT.split(answer.text))):
            labels = [m.strip("[] ").upper() for m in _CITATION.findall(sentence)]
            cited = [by_label[label] for label in labels if label in by_label]
            if not cited:
                report.uncited_sentences += 1
                cited = list(chunks)  # judge uncited sentences against all evidence
            evidence = " ".join(c.text for c in cited)
            if self.overlap(sentence, evidence) < self.min_overlap:
                report.ungrounded_sentences.append(sentence)
