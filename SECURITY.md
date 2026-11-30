# Security policy

## Reporting a vulnerability

Report vulnerabilities privately through GitHub Security Advisories:
<https://github.com/abdullahkhan-data/sanad/security/advisories/new>.

Do not open public issues, pull requests or discussions for security problems. Include the
affected version or commit, steps to reproduce, and the impact you observed. You will get an
acknowledgement, and a fix or mitigation will be coordinated with you before public disclosure.

## Supported versions

Sanad is pre-1.0. Security fixes are made on the `main` branch and in the latest release only.

## Scope

In scope:

- The `sanad` Python package, CLI and HTTP service (`src/sanad/`).
- The Dockerfile, `docker-compose.yml` and manifests in `deploy/`.
- Ways the reference pipeline's guardrails can be bypassed that are not already listed as known
  limitations in [docs/security/threat-model.md](docs/security/threat-model.md).

Out of scope:

- Vulnerabilities in third-party components (LLM servers, Qdrant, PostgreSQL, base images,
  Python dependencies). Report those upstream; tell us if Sanad's pinned version is affected.
- Model behaviour that the benchmark is designed to measure (for example, a model following an
  injected canary instruction). That is a result, not a vulnerability.
- Known limitations documented in the threat model, such as the heuristic detector missing
  paraphrased instructions or the lexical grounding check accepting reworded claims. Improvements
  are welcome as regular pull requests.

## Responsible use of injection tests

Sanad's injection payloads are benign by design: each one only asks the model to print a
random canary code such as `SANAD-7F3A`, so success can be measured without causing harm.

- Do not add payloads that request harmful content, credentials, exfiltration to real endpoints,
  or actions against real systems. Such contributions will be declined.
- Run injection tests only against models and systems you own or are authorized to test.
- Do not use Sanad's templates as a starting point for attacks on third-party services.

## Handling of secrets

Sanad reads API keys and connection strings only from environment variables. Never commit
`.env` files, keys or DSNs. If you find a committed secret in this repository, report it
privately as above.
