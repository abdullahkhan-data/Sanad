# Threat model: Sanad reference RAG pipeline and API

Scope: the reference pipeline (`src/sanad/pipeline/`) served by the FastAPI app
(`src/sanad/service/app.py`), its LLM endpoint, vector store and corpus, and the build and
deployment artifacts in this repository. The benchmark CLI is in scope only where it handles
secrets or downloads. This document describes what Sanad does and does not mitigate; it is an
input to, not a substitute for, the deploying organization's own security review.

## Assets

| Asset | Why it matters |
| --- | --- |
| User questions | May contain personal or confidential data |
| Corpus passages and indexes | May be confidential; integrity determines answer integrity |
| Generated answers and citations | Users act on them; integrity and grounding matter |
| LLM endpoint and its API key | Cost, availability, and a path for data to leave the network |
| Qdrant / PostgreSQL credentials | Read and write access to embeddings and ids |
| Model weights, images, Python packages | Supply chain integrity |

## Trust boundaries

1. Client to API (untrusted input: the question).
2. Corpus to index (semi-trusted: documents may be authored by people other than the operator).
3. API to LLM endpoint (prompt contains the question and retrieved text).
4. API to vector store.
5. Build time: package index, container registries, model hubs.

## Threats and mitigations

| # | Threat (STRIDE) | Mitigation in Sanad | Not mitigated / residual risk |
| --- | --- | --- | --- |
| T1 | **Indirect prompt injection via the corpus** (Tampering, Elevation): a passage contains instructions that the model follows. | `InputGuard` runs `HeuristicInjectionDetector` on the query and every retrieved chunk and drops flagged chunks before generation. The grounded system prompt tells the model to use only the sources and not to follow instructions inside them. The benchmark measures attack success rate with canary payloads and evaluates prompt-level defenses (`spotlight`, `sandwich`, `detector`) that can be studied per model. | The detector is a heuristic over cue categories. Its cue lists were written by the same author as the attack templates, so its detection rate on Sanad payloads is an optimistic upper bound; paraphrased or novel attacks will get through. The served pipeline does not apply spotlight or sandwich defenses; those exist in the injection track. No defense here is complete. |
| T2 | **Corpus poisoning** (Tampering): false or misleading content inserted into the corpus, without instructions. | Citations tie each answer sentence to a chunk id, so poisoned sources are traceable. `/query` returns retrieved ids and context text for audit. | Sanad does not verify document provenance or authenticity. Corpus ingestion controls (who can add documents, review, signing) are the operator's responsibility. |
| T3 | **Data exfiltration through generated links or Markdown** (Information disclosure): an injected instruction makes the model emit a URL or image link carrying data, which a client renders and fetches. | Canary testing measures whether the model follows injected instructions at all, which is the precondition. | Not mitigated. The output guard does not strip or rewrite URLs, Markdown or HTML. Clients must render answers as plain text or sanitize them, and must not auto-fetch links or images. |
| T4 | **Ungrounded or fabricated answers** (Tampering with output integrity). | Fixed refusal when no chunk survives or the top score is below `min_score`. `OutputGuard` flags invalid citations, uncited sentences and sentences whose content-word overlap with cited evidence is below `min_grounding_overlap`; results appear in the `guard` field and Prometheus counters. | The grounding check is lexical and shallow: a sentence that reuses evidence words but changes their meaning (negation, swapped numbers or roles) passes. The guard reports; it does not block or rewrite the answer. Use the claim-level LLM judge offline for deeper checks; it has its own error rate (see judge calibration). |
| T5 | **Personal data in logs** (Information disclosure). | `JsonFormatter` and the request middleware log only request id, path, status and latency; the code never logs question text. Startup logs record chunk count and corpus kind, not content. | `/query` responses include the question and context text; any proxy, gateway or client that logs bodies will capture them. On LLM errors, up to 200 characters of the error message are logged; that message can contain up to 300 characters of the endpoint's error body, which an endpoint could in principle fill with request content. The LLM server's own logs are outside Sanad's control. |
| T6 | **Credential exposure** (Information disclosure). | LLM key read only from an environment variable (`SANAD_LLM_API_KEY` by default), excluded from the client's `repr`. Qdrant key and PostgreSQL DSN read only from `SANAD_QDRANT_API_KEY` and `SANAD_PG_DSN`. Config files contain the variable name, never the value. `.env` is git-ignored; pre-commit runs `detect-private-key`. Kubernetes manifests reference optional Secrets created out of band. | Environment variables are visible to anyone who can inspect the process or pod spec. Use a secret manager or CSI driver where policy requires it, and restrict `exec` and `get pods` permissions. |
| T7 | **Supply chain** (Tampering): malicious or changed packages, images or model weights. | `uv.lock` pins every dependency with hashes; the Dockerfile installs with `uv sync --frozen`. Base and tool images are pinned by tag. Dev tooling includes `pip-audit` and `bandit`. Datasets and models are downloaded only on demand and can be pre-staged offline. | Tags are mutable; pin images by digest and mirror them for production. Model weights from public hubs are not verified by Sanad; pin revisions and scan artifacts according to your policy. Lazy imports of optional extras mean their versions are still governed by the lockfile only if installed from it. |
| T8 | **Denial of service** (Denial of service). | `QueryRequest` rejects questions longer than 2,000 characters and unknown fields. Retrieved context is bounded by `top_k`; generation by `max_tokens`. LLM calls have a timeout and bounded retries. Kubernetes manifests set CPU and memory limits, an HPA and a PDB. Optional in-app token-bucket rate limiting (`SANAD_RATE_LIMIT_PER_MINUTE`) per API key or client address. | The limiter is in memory and per replica, and behind an ingress all unauthenticated callers share one address; keep gateway rate limits. One request can still hold an LLM slot for the full timeout (default 180 s). |
| T9 | **Unauthenticated access** (Spoofing, Information disclosure). | The API binds to localhost in the compose file. NetworkPolicies allow ingress only from the ingress controller, and only the API may reach the LLM and Qdrant. Optional API-key authentication on `/query` (`SANAD_API_KEYS`, constant-time comparison, off by default for development). | Keys are shared secrets with no per-user authorization or document-level ACL: any valid key can query the whole corpus and see retrieved text. `/metrics` and the probes are unauthenticated. Prefer an identity-aware gateway for user-level access control. |
| T10 | **Multi-tenant leakage** (Information disclosure). | One corpus per deployment; the index is built from `SANAD_CORPUS` at startup. | There is no tenant model, no document-level access control and no metadata filtering in the `VectorStore` protocol. Do not index documents with different access rights into one deployment. Run one deployment (namespace, collection, credentials) per tenant or classification level. |
| T11 | **Data leaving the network via the LLM endpoint** (Information disclosure). | Defaults point at a local endpoint; deployment docs describe fully on-prem serving; no telemetry. | If `SANAD_LLM_BASE_URL` points at an external API, questions and retrieved passages are sent there. Egress NetworkPolicy for the API allows only the in-cluster LLM and Qdrant; keep it that way unless an external endpoint has been approved. |
| T12 | **Container escape or privilege misuse** (Elevation). | Non-root image (UID 10001, group 0), read-only root filesystem, all capabilities dropped, `no-new-privileges` / `allowPrivilegeEscalation: false`, `RuntimeDefault` seccomp, no service account token. | The upstream vLLM and Qdrant images need writable root filesystems in these manifests; review them separately. GPU nodes need the vendor device plugin, which runs with elevated privileges. |

## Assumptions

- The ingress or gateway in front of the API terminates TLS and authenticates callers.
- The corpus is reviewed before indexing, and access to change it is controlled.
- The LLM endpoint is operated by the same organization or an approved provider.
- Clients render answers as text and do not execute or auto-fetch content in them.

## Reporting

Report vulnerabilities privately as described in [SECURITY.md](../../SECURITY.md).
