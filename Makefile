# Developer tasks. Every target runs through uv, so no global installs are needed.
.DEFAULT_GOAL := help
UV ?= uv
EXTRAS ?= --extra serve --extra qdrant --extra faiss --extra data

.PHONY: help install lint format typecheck test cov check smoke gate security site serve docker clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-10s %s\n", $$1, $$2}'

install: ## Create the virtualenv with dev tools and common extras
	$(UV) sync $(EXTRAS)
	$(UV) run pre-commit install

lint: ## Ruff lint and format check
	$(UV) run ruff check
	$(UV) run ruff format --check

format: ## Apply ruff fixes and formatting
	$(UV) run ruff check --fix
	$(UV) run ruff format

typecheck: ## mypy --strict on src and tests
	$(UV) run mypy

test: ## Run the test suite
	$(UV) run pytest -q

cov: ## Tests with the coverage gate (90%)
	$(UV) run pytest -q --cov --cov-report=term --cov-fail-under=90

check: lint typecheck cov ## Everything CI runs on code

smoke: ## Offline benchmark on the bundled fixture (no LLM, no downloads)
	$(UV) run sanad run configs/smoke.yaml --only retrieval --only robustness --only ladder --output-dir results/scratch

gate: smoke ## Fail if the smoke benchmark regressed against the committed baseline
	$(UV) run sanad gate --baseline results/baselines/smoke.json --current results/scratch/smoke.json

security: ## Static analysis (bandit) and dependency audit (pip-audit)
	$(UV) run bandit -q -r src -ll
	$(UV) export --frozen --no-dev --no-hashes --no-emit-project $(EXTRAS) -o .audit-requirements.txt -q
	$(UV) run pip-audit -r .audit-requirements.txt --no-deps --disable-pip; rc=$$?; rm -f .audit-requirements.txt; exit $$rc

site: ## Export results into the static site and serve it on :8080
	$(UV) run sanad report results --site-dir site/data
	$(UV) run python -m http.server 8080 --directory site

serve: ## Run the HTTP API locally (needs an OpenAI-compatible endpoint)
	$(UV) run sanad serve

docker: ## Build the API image
	docker build -t sanad:0.1.0 .

clean: ## Remove caches and scratch results
	rm -rf .mypy_cache .ruff_cache .pytest_cache .coverage htmlcov results/scratch
