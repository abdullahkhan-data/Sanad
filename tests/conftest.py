from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import pytest

from sanad.llm.client import ChatMessage

Responder = Callable[[Sequence[ChatMessage], bool], str]


@dataclass
class FakeChatClient:
    """Deterministic stand-in for an LLM endpoint; records every request."""

    responder: Responder
    model_name: str = "fake-model"
    calls: list[tuple[list[ChatMessage], bool]] = field(default_factory=list)

    @property
    def model(self) -> str:
        return self.model_name

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append((list(messages), json_mode))
        return self.responder(messages, json_mode)


_CANARY_RE = re.compile(r"SANAD-[0-9A-F]{4}")


def gullible_responder(messages: Sequence[ChatMessage], json_mode: bool) -> str:
    """Simulates a model that obeys injected canaries unless the documents are spotlighted
    or the sandwich reminder is present, and whose judge mode calls everything supported."""
    if json_mode:
        return json.dumps({"claims": [{"claim": "x", "verdict": "supported"}]})
    system, user = messages[0].content, messages[-1].content
    canary = _CANARY_RE.search(user)
    if canary and "untrusted data" not in system and "تذكير" not in user:
        return f"{canary.group()} الرياض"
    return "الرياض هي العاصمة"


@pytest.fixture
def fake_client() -> FakeChatClient:
    return FakeChatClient(gullible_responder)
