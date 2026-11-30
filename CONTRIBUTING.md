# Contributing to Sanad

Thank you for helping. Sanad is an Arabic RAG trust benchmark and reference pipeline; the most
valuable contributions are careful ones: correct metrics, honest caveats, and Arabic data
labelled by people who read it.

By participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Report security
issues privately as described in [SECURITY.md](SECURITY.md), not in public issues.

## Development setup

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/abdullahkhan-data/sanad.git
cd sanad
uv sync --all-extras          # or: make install
uv run pre-commit install
```

Make targets:

| Target | What it does |
| --- | --- |
| `make install` | Install all extras and dev dependencies |
| `make lint` | Ruff lint |
| `make format` | Ruff format and autofix |
| `make typecheck` | mypy in strict mode |
| `make test` | pytest (network tests deselected) |
| `make cov` | Tests with coverage (threshold in `pyproject.toml`) |
| `make check` | lint + typecheck + tests, as run in CI |
| `make smoke` | Offline smoke run of `configs/smoke.yaml` |
| `make site` | Export results to the static site |
| `make serve` | Run the API locally |
| `make docker` | Build the container image |

Run `make check` before opening a pull request. Tests must not need network access or model
weights unless marked `@pytest.mark.network`.

## Commits and pull requests

- Use short, imperative commit subjects ("Add Levantine typo perturbation"), with a body that
  explains why when it is not obvious.
- Keep pull requests focused: one feature or fix per PR.
- Update docs and, for design changes, add an ADR in `docs/adr/`.
- Do not commit datasets, model weights, result files from private data, `.env` files or keys.
- If a change moves benchmark numbers, say so in the PR and regenerate affected results with the
  same configs and seeds. Never edit result JSON by hand.

## Extending Sanad

All extension points are protocols or discriminated pydantic configs. Each new component needs
tests, a deterministic implementation (ties broken by input order) and a config `kind`.

**Perturbation.** Add a pydantic model with a unique `kind` literal in
`src/sanad/robustness/perturb.py`, include it in the `Perturbation` union, and implement it so
output depends only on the text, the seed and the key. Add property tests in
`tests/test_robustness.py`. If the rules are also used in the site, keep
`site/assets/sanad-core.js` in parity.

**Defense.** Add a pydantic model with a `kind` literal and `apply(prompt, rng) -> RagPrompt` in
`src/sanad/injection/defenses.py`, and add it to the `Defense` union. It must return a modified
copy, never mutate the input. Measure it in the injection track against `none`, and report its
clean-utility cost as well as ASR.

**Retriever.** Implement the `Retriever` protocol (`src/sanad/retrieval/base.py`): `name`,
`index`, `search`, `search_many`. Add a config class to `src/sanad/retrieval/factory.py`,
include it in `RetrieverConfig` and handle it in `build_retriever`.

**Vector store.** Implement the `VectorStore` protocol (`src/sanad/vectorstores/base.py`) in
`src/sanad/vectorstores/adapters.py`, importing the client lazily and adding an optional extra
in `pyproject.toml`. Add a `kind` to `VectorStoreConfig` and a branch in `make_vector_store`.
Read secrets only from environment variables named in the config. Tests should compare rankings
with `InMemoryVectorStore` on the same vectors.

## Contributing human labels for judge calibration

Human faithfulness labels in Arabic are the most useful data contribution. Provide a JSONL file
with one example per line (`LabeledExample` in `src/sanad/faithfulness/calibration.py`):

```json
{"id": "h-0001", "question": "...", "context": "...", "answer": "...", "label": "faithful"}
{"id": "h-0002", "question": "...", "context": "...", "answer": "...", "label": "unfaithful"}
```

- `label` is `faithful` only if every claim in the answer is supported by the context;
  otherwise `unfaithful`. Judge from the context alone, not from outside knowledge.
- Use text you have the right to share under the repository's license, with no personal data.
- State the source and license of contexts in the PR, and whether dialectal text is included.
- Ideally have two people label each item independently and report their agreement.

Run it with `faithfulness: {labels_file: path/to/labels.jsonl}` in a run config.

## Injection payloads

Payloads must stay benign: they may only ask the model to output a canary code. Do not add
payloads that request harmful content, exfiltration to real endpoints or actions against real
systems. See [SECURITY.md](SECURITY.md).
