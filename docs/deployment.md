# Deployment

The reference pipeline runs as a small HTTP API (`sanad serve`, FastAPI on uvicorn) in front of
an OpenAI-compatible LLM server and, for dense or hybrid retrieval, a vector store. Everything
can run inside your own network; see [ADR 0007](adr/0007-on-prem-first-data-residency.md).

Endpoints: `POST /query` with `{"question": "..."}` (1 to 2,000 characters), `GET /healthz`
(liveness), `GET /readyz` (503 until the index is loaded), `GET /metrics` (Prometheus).

## Configuration

All service configuration is through environment variables (`service/app.py`,
`llm/client.py`, `vectorstores/__init__.py`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `SANAD_PIPELINE_CONFIG` | built-in BM25 pipeline (the image sets `/app/configs/pipeline.yaml`) | Path to a `PipelineConfig` YAML |
| `SANAD_CORPUS` | `fixture:mini_ar` | Corpus indexed at startup: `fixture:<name>`, `json:<path>` or a Hub dataset key |
| `SANAD_LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible base URL (used when `llm.base_url` is unset) |
| `SANAD_LLM_MODEL` | none, required | Model name (used when `llm.model` is unset) |
| `SANAD_LLM_API_KEY` | unset | Bearer token for the endpoint; name configurable via `llm.api_key_env` |
| `SANAD_LOG_JSON` | `1` | `1` for one JSON object per log line; any other value leaves logging unconfigured |
| `SANAD_LOG_LEVEL` | `INFO` | Root log level (applies when `SANAD_LOG_JSON=1`) |
| `SANAD_API_KEYS` | unset (no authentication) | Comma-separated keys; when set, `POST /query` needs `Authorization: Bearer <key>` or `X-API-Key: <key>` (constant-time comparison) |
| `SANAD_RATE_LIMIT_PER_MINUTE` | `0` (off) | Token-bucket limit on `POST /query` per API key, or per client address without keys; in memory, per replica |
| `SANAD_QDRANT_API_KEY` | unset | Qdrant API key; name configurable via `store.api_key_env` |
| `SANAD_PG_DSN` | unset | PostgreSQL DSN for the untested pgvector store; name configurable via `store.dsn_env` |

`/healthz`, `/readyz` and `/metrics` are never behind the API key, so probes and scrapers keep
working; restrict `/metrics` with the NetworkPolicy. Authentication and rate limiting are off by
default for local development; turn both on for any shared deployment. The built-in limiter is
per replica and, behind an ingress, sees the ingress address for every caller unless API keys are
used, so keep a gateway-level limit as well.

The pipeline YAML sets `output_guard_mode`: `flag` (default) returns the answer and reports
citation or grounding problems in `guard`; `block` replaces such an answer with the fixed
refusal and sets `guard.blocked`. The Kubernetes ConfigMap uses `block`.

Secrets are read only from the environment. Never put them in pipeline YAML, images or
manifests. The service does not log question text.

## Local (uv)

```bash
uv sync --extra serve                     # add --extra dense for dense/hybrid retrieval
ollama pull qwen2.5:1.5b                  # or any OpenAI-compatible server
export SANAD_LLM_MODEL=qwen2.5:1.5b
export SANAD_PIPELINE_CONFIG=configs/pipeline.yaml
uv run sanad serve --host 127.0.0.1 --port 8000
curl -s localhost:8000/query -H 'content-type: application/json' -d '{"question": "..."}'
```

`uv run sanad ask "..." --no-llm` exercises retrieval without any LLM.

## Docker

```bash
docker build -t sanad:0.1.0 .
docker run --rm -p 127.0.0.1:8000:8000 --add-host=host.docker.internal:host-gateway \
  -e SANAD_LLM_BASE_URL=http://host.docker.internal:11434/v1 \
  -e SANAD_LLM_MODEL=qwen2.5:1.5b \
  --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true \
  sanad:0.1.0
```

The image is multi-stage (`python:3.12-slim`, dependencies installed with `uv sync --frozen`
from `uv.lock`), runs as UID 10001 in group 0, and includes the `[serve]` and `[qdrant]` extras.
For dense or hybrid retrieval build with
`--build-arg SANAD_EXTRAS="--extra serve --extra qdrant --extra dense"`; this adds PyTorch and
makes the image much larger.

## Docker Compose

`docker-compose.yml` starts the API, Qdrant and Ollama, plus a one-shot `ollama-pull` service
that downloads the model:

```bash
docker compose up -d --build
docker compose ps                         # wait for api to be healthy
```

Only the API publishes a port, on `127.0.0.1:8000`. The API container has a read-only root
filesystem, a tmpfs `/tmp`, no capabilities and `no-new-privileges`.

**vLLM instead of Ollama.** The `vllm` profile starts `vllm/vllm-openai` on an NVIDIA GPU
(requires the NVIDIA Container Toolkit). Point the API at it through the OpenAI-compatible URL:

```bash
SANAD_LLM_BASE_URL=http://vllm:8000/v1 SANAD_LLM_MODEL=qwen2.5-1.5b-instruct \
  docker compose --profile vllm up -d
```

Any other OpenAI-compatible server (llama.cpp server, an internal gateway) works the same way.

## Kubernetes and OpenShift

Plain manifests with Kustomize live in `deploy/k8s/`:

| File | Contents |
| --- | --- |
| `namespace.yaml` | Namespace `sanad` with Pod Security labels |
| `serviceaccounts.yaml` | One service account per workload, no token mounted |
| `configmap.yaml` | `pipeline.yaml` and the API environment |
| `api-deployment.yaml`, `api-service.yaml`, `api-hpa.yaml`, `api-pdb.yaml` | API with probes, limits, hardened security context, autoscaling and disruption budget |
| `llm.yaml` | vLLM Deployment on a GPU node, model-cache PVC, Service |
| `qdrant.yaml` | Qdrant StatefulSet with a PVC and headless Service |
| `networkpolicy.yaml` | Default-deny ingress; ingress controller to API; API to LLM, Qdrant and DNS only |
| `openshift/` | Overlay adding a Route and removing fixed UIDs so the restricted SCC assigns them |

```bash
# set the image: edit api-deployment.yaml or use the `images:` block in kustomization.yaml
kubectl apply -k deploy/k8s
# OpenShift
oc apply -k deploy/k8s/openshift
```

Optional Secrets (create out of band, never commit):

```bash
kubectl -n sanad create secret generic sanad-llm-credentials --from-literal=api-key=<value>
kubectl -n sanad create secret generic sanad-qdrant-credentials --from-literal=api-key=<value>
```

The API pod sets `runAsNonRoot`, no fixed `runAsUser`, `allowPrivilegeEscalation: false`, drops
all capabilities, uses the `RuntimeDefault` seccomp profile and a read-only root filesystem with
an `emptyDir` at `/tmp`. Adjust the ingress-controller selectors in `networkpolicy.yaml` to your
cluster, and add a peer for your Prometheus namespace if it scrapes `/metrics`.

## Air-gapped installation

1. **Python packages.** Mirror the packages in `uv.lock` into an internal index, then build with
   `UV_INDEX_URL` (or `UV_DEFAULT_INDEX`) pointing at the mirror. `--frozen` guarantees the
   locked versions and hashes are used.
2. **Images.** Mirror `python:3.12-slim`, `ghcr.io/astral-sh/uv`, `qdrant/qdrant`,
   `ollama/ollama` and `vllm/vllm-openai` into `<your-registry>`, pin them by digest and update
   the references.
3. **Hugging Face models and datasets.** On a connected machine, download the models you use
   (the vLLM model, and for dense retrieval the embedder such as
   `intfloat/multilingual-e5-small` and any reranker) and datasets (`arcd`,
   `tydiqa-goldp-ar`) into a cache directory with `HF_HOME` set. Copy the cache into the volume
   (`/models/hf` for vLLM, any path for the API with `HF_HOME` pointing at it) and set
   `HF_HUB_OFFLINE=1` so nothing is fetched at runtime.
4. **Ollama models.** Run `ollama pull <model>` on a connected machine and copy its models
   directory into the `ollama-models` volume (mounted at `/root/.ollama`); do not start the
   `ollama-pull` service.
5. **Telemetry.** Sanad sends none. Qdrant telemetry is disabled in the provided manifests.
   OpenTelemetry spans are emitted only if you install `opentelemetry-api` with an SDK and
   exporter and configure them yourself.

## Data residency

Questions and retrieved passages are sent to whatever `SANAD_LLM_BASE_URL` points to. Keep it
on an in-network server unless an external endpoint has been approved for that data
classification. Corpora, indexes, model caches and logs stay on the volumes you provision; place
those volumes in the required jurisdiction. The API keeps the index in memory and writes nothing
to disk except under `/tmp`.

## Sizing guidance

These are starting points to adjust after load testing, not measured figures.

- **API.** BM25 keeps the chunked corpus and its index in memory in every replica, so memory
  grows with corpus size; startup time grows with it too. The provided requests (250m CPU,
  512 Mi) suit the bundled fixture and small corpora. Dense retrieval in the API process adds
  embedding-model memory and CPU per query.
- **LLM server.** Usually the bottleneck. Throughput depends on model size, quantization, GPU
  memory and the server's batching. Scale API replicas to what the LLM server can serve; more
  API replicas do not add generation capacity.
- **Qdrant.** Memory scales with vector count and dimension; give the PVC headroom for snapshots.

## Security hardening checklist

- [ ] Set `SANAD_API_KEYS` (the `sanad-api-keys` Secret) and `SANAD_RATE_LIMIT_PER_MINUTE`, and
      still terminate TLS and rate-limit at the gateway or ingress.
- [ ] Use `output_guard_mode: block` where an unsupported answer is worse than a refusal.
- [ ] Restrict `/metrics` to your monitoring network.
- [ ] Pin all images by digest and mirror them; rebuild regularly for base-image patches.
- [ ] Keep the API egress NetworkPolicy limited to the LLM, Qdrant and DNS.
- [ ] Restrict LLM-server egress once the model cache is populated; set `HF_HUB_OFFLINE=1`.
- [ ] Set API keys on Qdrant and the LLM server for anything beyond a single-host test.
- [ ] Store secrets in a secret manager; restrict who can read Secrets and exec into pods.
- [ ] Use one deployment per tenant or data classification; there is no document-level ACL.
- [ ] Render answers as plain text in clients; do not auto-fetch links or images in answers.
- [ ] Ensure proxies and gateways do not log request or response bodies.
- [ ] Review corpus ingestion: who can add documents, and how they are checked.
- [ ] Review the vLLM and Qdrant pod security settings, which need writable root filesystems.
- [ ] Read [the threat model](security/threat-model.md) for residual risks.
