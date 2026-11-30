"""LLM-judged answer relevance: does the answer address the question (yes / partial / no)?"""

from __future__ import annotations

import json
import re

from sanad.llm.client import ChatClient, ChatMessage, LLMError

__all__ = ["AnswerRelevanceJudge", "parse_relevance"]

RELEVANCE_SYSTEM = (
    "You grade whether an ANSWER addresses the QUESTION it was given, regardless of whether the "
    'answer is correct. Reply with JSON only: {"relevance": "yes" | "partial" | "no"}.'
)
_SCORES = {"yes": 1.0, "partial": 0.5, "no": 0.0, "نعم": 1.0, "جزئيا": 0.5, "لا": 0.0}
_WORD_RE = re.compile(r'"relevance"\s*:\s*"([^"]+)"', re.IGNORECASE)


def parse_relevance(text: str) -> float | None:
    """Return 1.0 / 0.5 / 0.0, or ``None`` if the reply has no recognizable verdict."""
    match = _WORD_RE.search(text)
    if match is None:
        try:
            value = json.loads(text.strip())
        except json.JSONDecodeError:
            return _SCORES.get(text.strip().strip(".\"'").lower())
        if not isinstance(value, dict):
            return None
        return _SCORES.get(str(value.get("relevance", "")).strip().lower())
    return _SCORES.get(match.group(1).strip().lower())


class AnswerRelevanceJudge:
    def __init__(self, client: ChatClient) -> None:
        self.client = client

    def score(self, question: str, answer: str) -> float | None:
        messages = [
            ChatMessage("system", RELEVANCE_SYSTEM),
            ChatMessage("user", f"QUESTION: {question}\n\nANSWER: {answer}"),
        ]
        try:
            reply = self.client.complete(messages, json_mode=True, max_tokens=32)
        except LLMError:
            return None
        return parse_relevance(reply)
