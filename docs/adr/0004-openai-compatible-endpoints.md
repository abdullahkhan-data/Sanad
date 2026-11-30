# ADR 0004: OpenAI-compatible endpoint for generator and judge

- Status: Accepted
- Date: 2026-11-30

## Context

Sanad needs an LLM for grounded generation, the optional LLM query rewriter, the claim-level
faithfulness judge and the answer-relevance judge. Users range from a laptop with Ollama to
organizations that may only use models hosted inside their own network. Tying Sanad to a single
vendor SDK would exclude many of them and would make the benchmark depend on one provider's
availability and pricing.

Most local and hosted serving stacks (Ollama, vLLM, llama.cpp server, and many hosted APIs)
expose the OpenAI chat-completions wire format.

## Decision

- All LLM access goes through the `ChatClient` protocol (`llm/client.py`), with one
  implementation, `OpenAICompatibleClient`, a small `httpx` client for `POST /chat/completions`.
- Endpoint and model come from `LLMConfig` or the environment (`SANAD_LLM_BASE_URL`,
  `SANAD_LLM_MODEL`); the base URL defaults to local Ollama (`http://localhost:11434/v1`).
- The API key is read only from an environment variable (default `SANAD_LLM_API_KEY`, name
  configurable via `api_key_env`), never from config files or code, and is excluded from the
  client's `repr`.
- Retries with exponential backoff cover transport errors and 408/409/429/5xx responses.
  Temperature defaults to 0 and the run seed is sent with each request.
- Bring your own judge: the judge is whatever endpoint is configured. In `sanad run` the judge
  and the generator share the run's `llm` config; `run_rag_eval` accepts a separate
  `judge_client` for programmatic use. Judge parsing tolerates prose, code fences, synonyms and
  Arabic verdicts, with one repair turn before recording a judge failure.

## Consequences

- Any OpenAI-compatible server works without code changes, including fully on-prem ones.
- Features outside the common subset (tool calling, logprobs, provider-specific safety settings)
  are not used.
- `seed` and `response_format: json_object` are best-effort; servers that ignore them can produce
  run-to-run variation, which result metadata cannot fully capture.
- Using the same model as generator and judge risks self-preference bias. Judge calibration
  (construction and human labels) quantifies judge agreement, and users can point the judge at a
  different model programmatically.

## Alternatives considered

- **Vendor SDKs** (one per provider). Rejected: more dependencies and code paths, and no benefit
  for the chat-completions subset Sanad uses.
- **An LLM framework abstraction layer.** Rejected: large dependency tree for a single endpoint
  call; harder to audit for on-prem use.
- **Local-only inference in process** (for example `transformers`). Rejected as the only path: it
  couples the benchmark to one runtime and GPU setup. Users can still serve such a model behind
  an OpenAI-compatible server.
