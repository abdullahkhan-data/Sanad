from __future__ import annotations

import json

import httpx
import pytest

from sanad.llm import ChatMessage, LLMConfig, LLMError, OpenAICompatibleClient, RagPrompt

MESSAGES = [ChatMessage("system", "s"), ChatMessage("user", "u")]


def _ok(content: str = "مرحبا") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        },
    )


def _client(handler: httpx.MockTransport, **kwargs: object) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        base_url="http://llm.test/v1",
        model_name="m",
        transport=handler,
        sleep=lambda _s: None,
        **kwargs,  # type: ignore[arg-type]
    )


def test_complete_sends_openai_payload_and_tracks_usage() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok()

    with _client(httpx.MockTransport(handler), api_key="k-123", seed=5) as client:
        assert client.complete(MESSAGES, json_mode=True, max_tokens=9) == "مرحبا"
        assert client.model == "m"
        assert client.usage.calls == 1
        assert client.usage.prompt_tokens == 7
        assert client.usage.completion_tokens == 3
    request = seen[0]
    assert request.url == "http://llm.test/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer k-123"
    body = json.loads(request.content)
    assert body["model"] == "m"
    assert body["max_tokens"] == 9
    assert body["seed"] == 5
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][1] == {"role": "user", "content": "u"}


def test_no_auth_header_without_key_and_key_not_in_repr() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok()

    client = _client(httpx.MockTransport(handler))
    client.complete(MESSAGES)
    assert "Authorization" not in seen[0].headers
    assert "seed" not in json.loads(seen[0].content)
    assert "secret" not in repr(_client(httpx.MockTransport(handler), api_key="secret"))


def test_retries_transient_errors_then_succeeds() -> None:
    attempts = iter([httpx.Response(503), "boom", _ok("done")])

    def handler(request: httpx.Request) -> httpx.Response:
        nxt = next(attempts)
        if nxt == "boom":
            raise httpx.ConnectError("refused", request=request)
        assert isinstance(nxt, httpx.Response)
        return nxt

    assert _client(httpx.MockTransport(handler)).complete(MESSAGES) == "done"


def test_gives_up_after_retries() -> None:
    client = _client(httpx.MockTransport(lambda r: httpx.Response(429)), max_retries=1)
    with pytest.raises(LLMError, match="after 2 attempts"):
        client.complete(MESSAGES)


@pytest.mark.parametrize(
    "response",
    [httpx.Response(400, text="bad request"), httpx.Response(200, json={"choices": []})],
)
def test_client_errors_are_not_retried(response: httpx.Response) -> None:
    with pytest.raises(LLMError):
        _client(httpx.MockTransport(lambda r: response)).complete(MESSAGES)


def test_config_resolution_prefers_config_then_env() -> None:
    env = {
        "SANAD_LLM_MODEL": "env-model",
        "SANAD_LLM_API_KEY": "k",
        "SANAD_LLM_BASE_URL": "http://x/v1/",
    }
    assert LLMConfig().resolve(env) == ("http://x/v1", "env-model", "k")
    assert LLMConfig(model="cfg").resolve({}) == ("http://localhost:11434/v1", "cfg", None)
    assert LLMConfig(api_key_env="OTHER").resolve({"SANAD_LLM_MODEL": "m", "OTHER": "o"})[2] == "o"
    with pytest.raises(LLMError, match="no model"):
        LLMConfig().resolve({})
    with pytest.raises(ValueError, match="api_key"):
        LLMConfig.model_validate({"api_key": "never-in-config"})


def test_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SANAD_LLM_MODEL", "qwen")
    monkeypatch.delenv("SANAD_LLM_API_KEY", raising=False)
    client = OpenAICompatibleClient.from_config(LLMConfig(max_tokens=99), seed=3)
    assert (client.model, client.max_tokens, client.seed, client.api_key) == ("qwen", 99, 3, None)
    client.close()


def test_rag_prompt_rendering() -> None:
    prompt = RagPrompt(question="سؤال؟", passages=("نص أول", "نص ثان"), reminder="تذكير")
    system, user = prompt.messages()
    assert system.role == "system"
    assert "[1]\nنص أول" in user.content
    assert "[2]\nنص ثان" in user.content
    assert user.content.endswith("السؤال: سؤال؟\n\nتذكير")
    assert "لا توجد مستندات" in RagPrompt(question="q", passages=()).messages()[1].content
