"""A minimal client for any OpenAI-compatible chat-completions endpoint.

Works with Ollama (``http://localhost:11434/v1``), vLLM, llama.cpp server and hosted APIs.
Endpoint, model and key come from configuration or environment variables; the API key is only
ever read from the environment, never from config files or code.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Literal, Protocol, Self, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "DEFAULT_BASE_URL",
    "ChatClient",
    "ChatMessage",
    "LLMConfig",
    "LLMError",
    "OpenAICompatibleClient",
    "Usage",
]

DEFAULT_BASE_URL = "http://localhost:11434/v1"
_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


class LLMError(RuntimeError):
    """The endpoint returned an error or an unusable response."""


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(slots=True)
class Usage:
    """Running totals, recorded in result metadata."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


@runtime_checkable
class ChatClient(Protocol):
    """Anything that can turn chat messages into a completion string."""

    @property
    def model(self) -> str: ...

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> str: ...


class LLMConfig(BaseModel):
    """Generation settings. Unset fields fall back to ``SANAD_LLM_*`` environment variables."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_url: str | None = None
    """Defaults to ``$SANAD_LLM_BASE_URL``, then to local Ollama."""
    model: str | None = None
    """Defaults to ``$SANAD_LLM_MODEL``; required one way or the other."""
    api_key_env: str = "SANAD_LLM_API_KEY"
    """Name of the environment variable that holds the API key (may be unset for local servers)."""
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, gt=0)
    timeout_s: float = Field(default=180.0, gt=0)
    max_retries: int = Field(default=2, ge=0)

    def resolve(self, env: dict[str, str] | None = None) -> tuple[str, str, str | None]:
        """Return ``(base_url, model, api_key)`` after applying environment fallbacks."""
        env = dict(os.environ) if env is None else env
        base_url = self.base_url or env.get("SANAD_LLM_BASE_URL") or DEFAULT_BASE_URL
        model = self.model or env.get("SANAD_LLM_MODEL")
        if not model:
            raise LLMError("no model configured: set llm.model in the config or SANAD_LLM_MODEL")
        return base_url.rstrip("/"), model, env.get(self.api_key_env) or None


@dataclass
class OpenAICompatibleClient:
    """Synchronous chat-completions client with retries and usage accounting."""

    base_url: str
    model_name: str
    api_key: str | None = field(default=None, repr=False)
    temperature: float = 0.0
    max_tokens: int = 256
    timeout_s: float = 180.0
    max_retries: int = 2
    seed: int | None = None
    transport: httpx.BaseTransport | None = field(default=None, repr=False)
    sleep: Callable[[float], None] = field(default=time.sleep, repr=False)
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._http = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=self.timeout_s,
            transport=self.transport,
        )

    @classmethod
    def from_config(cls, config: LLMConfig, *, seed: int | None = None) -> Self:
        base_url, model, api_key = config.resolve()
        return cls(
            base_url=base_url,
            model_name=model,
            api_key=api_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout_s=config.timeout_s,
            max_retries=config.max_retries,
            seed=seed,
        )

    @property
    def model(self) -> str:
        return self.model_name

    def _payload(
        self, messages: Sequence[ChatMessage], json_mode: bool, max_tokens: int | None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> str:
        payload = self._payload(messages, json_mode, max_tokens)
        started = time.perf_counter()
        last_error = "no attempt made"
        for attempt in range(self.max_retries + 1):
            if attempt:
                self.sleep(min(2.0**attempt, 30.0))
            try:
                response = self._http.post("/chat/completions", json=payload)
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            if response.status_code in _RETRY_STATUS:
                last_error = f"HTTP {response.status_code}"
                continue
            if response.is_error:
                raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")
            text = self._parse(response)
            self.usage.seconds += time.perf_counter() - started
            return text
        raise LLMError(f"request failed after {self.max_retries + 1} attempts ({last_error})")

    def _parse(self, response: httpx.Response) -> str:
        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"malformed completion response: {response.text[:300]}") from exc
        usage = body.get("usage") or {}
        self.usage.calls += 1
        self.usage.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.usage.completion_tokens += int(usage.get("completion_tokens") or 0)
        return str(content or "")

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
