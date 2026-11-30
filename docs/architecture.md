# Architecture

Sanad has two parts that share one code base:

1. **A benchmark** that measures Arabic RAG trust properties: retrieval quality, robustness to
   dialect, Arabizi and orthographic noise, LLM-judge reliability, end-to-end grounded answering
   and resistance to indirect prompt injection.
2. **A reference Arabic RAG pipeline** that the benchmark evaluates and that can be served over
   HTTP (`sanad serve`).

The same `RagPipeline` object (`src/sanad/pipeline/rag.py`) is used by the benchmark tracks, the
improvement-ladder experiment and the HTTP service, so what is measured is what is deployed.

## Pipeline stages

```mermaid
flowchart LR
    Q[User question] --> QP["Query processors<br/>arabizi_to_arabic, dialect_to_msa, llm_rewrite"]
    QP --> R{Retriever}
    R --> BM25[BM25]
    R --> DENSE["Dense: Embedder + VectorStore"]
    R --> HYB["Hybrid: RRF or weighted fusion"]
    BM25 --> RR
    DENSE --> RR
    HYB --> RR
    RR["Optional cross-encoder reranker"] --> IG["Input guard<br/>heuristic injection detector"]
    IG -->|no chunks left or score below min_score| REF[Fixed refusal]
    IG --> GEN["Grounded generator<br/>cites S1, S2, ... or refuses"]
    GEN --> OG["Output guard<br/>citation validity + lexical grounding"]
    OG --> A["RagAnswer JSON<br/>answer, citations, guard report, timings"]
```

Stage by stage (`RagPipeline.answer`):

1. **Query processing** runs each configured `QueryProcessor` in order. The rule-based stages map
   Arabizi to Arabic script (`pipeline/arabizi.py`: segmentation rules produce candidate
   spellings, and a `Vocabulary` built from the indexed chunks picks one; see
   [ADR 0009](adr/0009-arabizi-vocabulary-disambiguation.md)) and dialect function words back to
   MSA; `llm_rewrite` asks the LLM for a short MSA rewrite.
2. **Retrieval** returns the top `top_k` chunks. Chunking happens once at index time
   (`pipeline/chunking.py`); chunk ids map back to source passages for evaluation.
3. **Reranking** (optional) rescores `candidate_k` first-stage candidates with a cross-encoder.
4. **Input guard** flags the query and drops retrieved chunks that the heuristic injection
   detector flags. If nothing is left, or the best score is below `min_score`, the pipeline
   refuses without calling the LLM.
5. **Grounded generation** labels chunks `[S1]`, `[S2]`, ..., requires a citation after each
   sentence and a fixed Arabic refusal sentence when the sources are insufficient.
6. **Output guard** records invalid citations, uncited sentences and sentences whose content
   words overlap the cited evidence less than `min_grounding_overlap`. It reports; it does not
   rewrite the answer.

Each stage is wrapped in an OpenTelemetry span when `opentelemetry-api` is installed
(`src/sanad/tracing.py`); otherwise spans are no-ops.

## Protocols

Every swappable component is a `typing.Protocol`, so alternatives can be added without changing
the callers. All implementations must be deterministic for equal inputs (ties broken by corpus or
insertion order).

| Protocol | Module | Contract | Implementations |
| --- | --- | --- | --- |
| `Retriever` | `sanad.retrieval.base` | `name`, `index(passages)`, `search(query, k)`, `search_many(queries, k)` returning `ScoredPassage(passage_id, score)` | `BM25Retriever` (`retrieval/bm25.py`), `DenseRetriever` (`retrieval/dense.py`), `HybridRetriever` (`retrieval/hybrid.py`), `RerankingRetriever` (`retrieval/rerank.py`) |
| `Embedder` | `sanad.embeddings` | `name`, `dim`, `embed_documents`, `embed_queries`; L2-normalized float32 matrices | `HashingEmbedder` (no download), `SentenceTransformerEmbedder` (`[dense]` extra) |
| `VectorStore` | `sanad.vectorstores.base` | `name`, `add(ids, vectors)`, `search(queries, k)`, `__len__`; inner product on normalized vectors | `InMemoryVectorStore` (default), `FaissVectorStore`, `QdrantVectorStore`, `PgVectorStore` (untested reference) in `vectorstores/adapters.py` |
| `Reranker` | `sanad.retrieval.rerank` | `name`, `score(query, texts)` | `CrossEncoderReranker` (`[dense]` extra) |
| `QueryProcessor` | `sanad.pipeline.query` | `name`, `__call__(query) -> str` | `ArabiziToArabic`, `DialectToMSA`, `LLMQueryRewriter` |
| `Vocabulary` | `sanad.pipeline.arabizi` | `count(normalized_word) -> int` | `CorpusVocabulary` (built from the indexed chunks) |
| `ChatClient` | `sanad.llm.client` | `model`, `complete(messages, json_mode=, max_tokens=) -> str` | `OpenAICompatibleClient` (Ollama, vLLM, llama.cpp server, hosted APIs) |
| `Defense` | `sanad.injection.defenses` | pydantic model with `kind` and `apply(prompt, rng) -> RagPrompt`; stacks apply in order | `SpotlightDefense` (optional datamarking), `SandwichDefense`, `DetectorDefense` |
| `Chunker` | `sanad.pipeline.chunking` | `chunk(passage) -> list[Passage]` | `SentenceChunker`, `HeaderChunker` |

Configuration is declarative: `PipelineConfig`, `RetrieverConfig`, `VectorStoreConfig` and the
track configs are pydantic models with `extra="forbid"`, loaded from YAML. A typo in a config is
a validation error, not a silently ignored key.

## Benchmark data flow

```mermaid
flowchart TB
    CFG["Run config YAML<br/>configs/*.yaml"] --> LOAD["load_config<br/>RunConfig, pydantic"]
    DS["Dataset<br/>fixture:, json:, arcd, tydiqa-goldp-ar"] --> RUN
    LOAD --> RUN["runner.run<br/>seed, bootstrap_resamples"]
    RUN --> T1[retrieval]
    RUN --> T2[robustness]
    RUN --> T3[ladder]
    RUN --> T4["faithfulness<br/>judge calibration"]
    RUN --> T5[rag_eval]
    RUN --> T6[injection]
    LLM["OpenAI-compatible endpoint"] -.-> T4
    LLM -.-> T5
    LLM -.-> T6
    T1 --> RES["results/NAME.json<br/>RunResult + metadata"]
    T2 --> RES
    T3 --> RES
    T4 --> RES
    T5 --> RES
    T6 --> RES
    RES --> REP["sanad report<br/>Markdown tables"]
    RES --> SITE["sanad report --site-dir<br/>static site data"]
    RES --> GATE["sanad gate<br/>regression check, exit 1 on drop"]
```

- The retrieval, robustness and ladder tracks need no LLM. Faithfulness, rag_eval and injection
  call the configured endpoint; `sanad run --only retrieval` skips the rest.
- Every result file records metadata (package versions, git state, models, LLM usage) next to the
  metrics, and every metric carries a 95% interval and its sample size
  (see [evaluation.md](evaluation.md)).
- `RunResult.headline()` flattens results to `section/name/metric` keys, which is what the
  regression gate compares.

## Deployment topology

```mermaid
flowchart LR
    C[Client] -->|HTTPS| ING["Ingress or OpenShift Route"]
    ING --> API["sanad-api<br/>FastAPI, 2+ replicas<br/>POST /query, /healthz, /readyz, /metrics"]
    API -->|"OpenAI-compatible HTTP"| LLM["LLM server<br/>Ollama or vLLM on GPU"]
    API -.->|"dense/hybrid only"| QD["Qdrant<br/>StatefulSet + PVC"]
    PROM[Prometheus] -.->|scrape /metrics| API
    LLM --- MC[("Model cache<br/>PVC or volume")]
```

- The API process holds the pipeline. At startup it loads `SANAD_PIPELINE_CONFIG`, builds the
  retriever and indexes `SANAD_CORPUS`; `/readyz` returns 503 until the index is loaded.
- With the default BM25 pipeline each replica keeps its own in-memory index and Qdrant is not
  used. With a dense or hybrid retriever and `store: {kind: qdrant, url: ...}`, embeddings go to
  Qdrant.
- The LLM server is any OpenAI-compatible endpoint. The compose file ships Ollama (CPU or GPU)
  and an optional vLLM profile; the Kubernetes manifests ship vLLM on a GPU node.
- Nothing in Sanad sends telemetry. Prometheus metrics are pulled from `/metrics`, and traces
  are emitted only if the operator installs and configures an OpenTelemetry SDK.

Deployment details are in [deployment.md](deployment.md); the security analysis is in
[security/threat-model.md](security/threat-model.md); design rationale is in [adr/](adr/README.md).

## Source layout

| Path | Contents |
| --- | --- |
| `src/sanad/normalize.py`, `analysis.py` | Arabic normalization and the BM25 analyzer (stopwords, definite article) |
| `src/sanad/robustness/` | Seeded perturbations: Arabizi, diacritics, orthographic, keyboard typos, dialect |
| `src/sanad/retrieval/`, `embeddings.py`, `vectorstores/` | Retrievers, metrics, fusion, reranking, vector stores |
| `src/sanad/pipeline/` | Chunking, query processing, generation, guardrails, `RagPipeline` |
| `src/sanad/llm/` | OpenAI-compatible client and RAG prompt construction |
| `src/sanad/faithfulness/` | Claim-level judge, answer-relevance judge, calibration |
| `src/sanad/injection/` | Canary payloads, heuristic detector, prompt-level defenses |
| `src/sanad/tracks/`, `runner.py`, `results.py`, `stats.py` | Benchmark tracks, orchestration, result schema, statistics |
| `src/sanad/report.py`, `gate.py`, `cli.py` | Reporting, regression gate, command line |
| `src/sanad/service/app.py` | FastAPI service |
