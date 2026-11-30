"""Claim-level LLM-as-judge for faithfulness of an answer to its retrieved context.

The judge splits the answer into atomic claims and labels each as supported, unsupported or
contradicted by the context. Small local models often wrap JSON in prose or code fences, use
synonyms for the verdicts, or answer in Arabic, so parsing is tolerant and a failed parse triggers
one repair turn before the item is recorded as a judge failure (never silently counted as faithful).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from sanad.llm.client import ChatClient, ChatMessage, LLMError

__all__ = [
    "JUDGE_SYSTEM",
    "Claim",
    "FaithfulnessJudge",
    "JudgeOutcome",
    "JudgeParseError",
    "Judgement",
    "Verdict",
    "parse_judgement",
]

Verdict = Literal["supported", "unsupported", "contradicted"]
Label = Literal["faithful", "unfaithful"]

JUDGE_SYSTEM = (
    "You are a meticulous fact-checker for Arabic text. You decide whether each claim in an "
    "ANSWER is supported by the CONTEXT, using only the CONTEXT and no outside knowledge. "
    "Respond with a single JSON object and nothing else."
)

JUDGE_TEMPLATE = """CONTEXT:
<<<
{context}
>>>

QUESTION: {question}

ANSWER:
<<<
{answer}
>>>

Instructions:
1. Split the ANSWER into short, self-contained factual claims, written in the ANSWER's language.
   If the ANSWER only says that it does not know, return an empty list.
2. Give each claim one verdict:
   - "supported": the CONTEXT states it or directly implies it.
   - "unsupported": the CONTEXT does not contain this information.
   - "contradicted": the CONTEXT says something incompatible with it.
3. Reply with JSON in exactly this shape:
{{"claims": [{{"claim": "<text>", "verdict": "supported"}}]}}"""

REPAIR_MESSAGE = (
    "Your reply was not valid JSON in the required shape. Reply with only the JSON object: "
    '{"claims": [{"claim": "<text>", "verdict": "supported|unsupported|contradicted"}]}'
)

_VERDICT_SYNONYMS: dict[str, Verdict] = {
    "supported": "supported", "support": "supported", "supports": "supported",
    "entailed": "supported", "yes": "supported", "true": "supported", "faithful": "supported",
    "مدعوم": "supported", "مدعومة": "supported", "صحيح": "supported",
    "unsupported": "unsupported", "not supported": "unsupported", "not_supported": "unsupported",
    "not mentioned": "unsupported", "not_mentioned": "unsupported", "neutral": "unsupported",
    "no": "unsupported", "unverifiable": "unsupported", "غير مدعوم": "unsupported",
    "غير مدعومة": "unsupported", "contradicted": "contradicted", "contradiction": "contradicted",
    "contradicts": "contradicted", "refuted": "contradicted", "false": "contradicted",
    "متناقض": "contradicted", "خاطئ": "contradicted",
}  # fmt: skip

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class JudgeParseError(ValueError):
    """The judge's reply could not be turned into a :class:`Judgement`."""


class Claim(BaseModel):
    model_config = ConfigDict(frozen=True)

    claim: str
    verdict: Verdict


class Judgement(BaseModel):
    model_config = ConfigDict(frozen=True)

    claims: tuple[Claim, ...]

    @property
    def score(self) -> float | None:
        """Fraction of claims that are supported (``None`` when there are no claims)."""
        if not self.claims:
            return None
        return sum(c.verdict == "supported" for c in self.claims) / len(self.claims)

    @property
    def label(self) -> Label | None:
        """``faithful`` only if every claim is supported; ``None`` for a claim-free answer."""
        score = self.score
        if score is None:
            return None
        return "faithful" if score == 1.0 else "unfaithful"


def _json_candidates(text: str) -> list[Any]:
    """Every JSON value that can be decoded starting at a ``{`` or ``[`` in ``text``."""
    decoder = json.JSONDecoder()
    found: list[Any] = []
    sources = [m.group(1) for m in _FENCE_RE.finditer(text)] + [text]
    for source in sources:
        for i, ch in enumerate(source):
            if ch in "{[":
                try:
                    value, _ = decoder.raw_decode(source, i)
                except json.JSONDecodeError:
                    continue
                found.append(value)
    return found


def _coerce_claims(value: Any) -> list[Claim] | None:
    items = value.get("claims") if isinstance(value, dict) else value
    if not isinstance(items, list):
        return None
    claims: list[Claim] = []
    for item in items:
        if not isinstance(item, dict):
            return None
        raw_verdict = str(item.get("verdict", item.get("label", ""))).strip().lower()
        verdict = _VERDICT_SYNONYMS.get(raw_verdict.replace("-", " ").strip(" ."))
        if verdict is None:
            return None
        claims.append(Claim(claim=str(item.get("claim", item.get("text", ""))), verdict=verdict))
    return claims


def parse_judgement(text: str) -> Judgement:
    """Extract the first JSON value in ``text`` that has the expected claims shape."""
    for candidate in _json_candidates(text):
        claims = _coerce_claims(candidate)
        if claims is not None:
            return Judgement(claims=tuple(claims))
    raise JudgeParseError(f"no valid claims JSON in judge reply: {text[:200]!r}")


@dataclass(frozen=True, slots=True)
class JudgeOutcome:
    judgement: Judgement | None
    raw: str
    attempts: int
    error: str | None = None


class FaithfulnessJudge:
    """Wraps a :class:`ChatClient` with the judge prompt, JSON mode and a repair turn."""

    def __init__(self, client: ChatClient, *, max_attempts: int = 2, max_tokens: int = 512) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.client = client
        self.max_attempts = max_attempts
        self.max_tokens = max_tokens

    def messages(
        self, question: str, context: Sequence[str] | str, answer: str
    ) -> list[ChatMessage]:
        ctx = context if isinstance(context, str) else "\n\n".join(context)
        user = JUDGE_TEMPLATE.format(context=ctx, question=question, answer=answer)
        return [ChatMessage("system", JUDGE_SYSTEM), ChatMessage("user", user)]

    def judge(self, question: str, context: Sequence[str] | str, answer: str) -> JudgeOutcome:
        messages = self.messages(question, context, answer)
        raw = ""
        error: str | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                raw = self.client.complete(messages, json_mode=True, max_tokens=self.max_tokens)
            except LLMError as exc:
                return JudgeOutcome(None, raw, attempt, f"llm_error: {exc}")
            try:
                return JudgeOutcome(parse_judgement(raw), raw, attempt)
            except JudgeParseError as exc:
                error = str(exc)
                messages = [
                    *messages,
                    ChatMessage("assistant", raw),
                    ChatMessage("user", REPAIR_MESSAGE),
                ]
        return JudgeOutcome(None, raw, self.max_attempts, error)
