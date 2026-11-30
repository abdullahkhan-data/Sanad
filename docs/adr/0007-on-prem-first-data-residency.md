# ADR 0007: On-prem first and data residency

- Status: Accepted
- Date: 2026-11-30

## Context

Many organizations that would use an Arabic RAG system operate under data residency and data
classification rules that restrict sending documents or user questions to services outside
their own infrastructure or jurisdiction. Others run in networks without internet access. An
evaluation tool that only works against hosted APIs, or that phones home, cannot be used in
those settings, and the people who most need Arabic RAG evaluation would be excluded.

## Decision

- Every component Sanad needs can run inside the operator's environment: the API container, a
  local or self-hosted OpenAI-compatible LLM server (Ollama, vLLM, llama.cpp server), Qdrant or
  the in-memory store, and locally cached embedding models.
- The defaults point at local services: the LLM base URL defaults to `http://localhost:11434/v1`;
  the vector store defaults to in-memory; the bundled `fixture:mini_ar` dataset needs no
  download.
- Sanad sends no telemetry. `tracing.py` emits OpenTelemetry spans only if the operator installs
  and configures an SDK and exporter. Prometheus metrics are pulled, not pushed. The Qdrant
  manifests set `QDRANT__TELEMETRY_DISABLED=true`.
- Public datasets and models are downloaded only on demand and can be pre-loaded into a cache
  for offline use (`HF_HUB_OFFLINE=1`); see `docs/deployment.md`.
- The service never logs question text, since questions may contain personal data.
- Deployment artifacts (Dockerfile, compose file, plain Kubernetes and OpenShift manifests) are
  part of the repository and assume no cloud-specific services.

## Consequences

- Organizations can evaluate and run the pipeline without data leaving their network, subject to
  their own review of the deployment.
- Small local models are the baseline in examples, so measured quality reflects what runs on
  modest hardware, not the strongest hosted models.
- Operators carry the burden of model serving, GPU capacity, patching and mirroring of images,
  packages and model weights.
- Sanad cannot guarantee residency by itself: if a user points `SANAD_LLM_BASE_URL` at an
  external API, data goes there. Documentation calls this out.

## Alternatives considered

- **Hosted-API first, local optional.** Rejected: excludes regulated and offline users and makes
  results depend on external services.
- **Managed vector database only.** Rejected for the same reason; see ADR 0005.
- **Built-in telemetry with opt-out.** Rejected: opt-out telemetry is not acceptable in many
  regulated environments.
