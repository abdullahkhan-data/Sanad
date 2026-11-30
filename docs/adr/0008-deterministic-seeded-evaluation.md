# ADR 0008: Deterministic seeded evaluation with bootstrap and Wilson intervals

- Status: Accepted
- Date: 2026-11-30

## Context

Sanad's tracks run on a few dozen to a few hundred questions, and LLM-backed tracks are often
smaller because each call costs time. At these sizes, differences of one or two points between
configurations are frequently noise. Benchmarks that report bare point estimates invite
over-reading. Results must also be reproducible: two runs of the same config should produce the
same numbers, so a regression gate can tell a real change from randomness.

## Decision

- Every run has one integer `seed` (default 13) in `RunConfig`. All sampling derives from it:
  question subsampling, perturbations (seeded per question key), unanswerable-question
  selection, injection canaries and trial subsampling, and bootstrap resampling. Python's
  `random.Random` instances are created per purpose, never the global generator.
- Retrievers and vector stores break ties by corpus or insertion order, so rankings are
  deterministic.
- LLM calls use temperature 0 by default and send the run seed to the endpoint.
- `stats.py` (no external dependencies) provides:
  - `bootstrap_mean`: percentile bootstrap 95% interval for means of per-item scores
    (`bootstrap_resamples`, default 1000, minimum 100).
  - `paired_bootstrap_delta`: interval for the mean per-item difference between two systems on
    the same items.
  - `wilson_interval`: Wilson score interval for proportions such as attack success rate, which
    behaves well near 0 and 1 and at small n.
  - `cohen_kappa`: chance-corrected agreement for judge calibration.
- Track metrics are reported as `Estimate(value, low, high, n)` (judge calibration reports
  accuracy, kappa and a confusion matrix with n), and result files carry metadata
  (versions, git state, models, LLM usage).

## Consequences

- Non-LLM tracks are deterministic for a given code version, config and dataset (dense
  embeddings can still differ slightly across hardware and library versions).
- LLM tracks are reproducible only to the extent the server honours temperature 0 and the seed;
  batching and hardware differences can still change outputs.
- Intervals make clear when two configurations are not distinguishable, which sometimes makes
  results less quotable but more honest.
- The regression gate compares point estimates with a fixed tolerance; it does not test
  significance. Choose the tolerance with the reported intervals in mind.

## Alternatives considered

- **Point estimates only.** Rejected for the reasons in Context.
- **Normal-approximation (Wald) intervals for proportions.** Rejected: poor coverage near 0 and 1,
  which is where attack success rates often are.
- **Multiple seeds averaged.** Not the default because of LLM cost; users can run the same
  config with several seeds and compare.
- **SciPy or statsmodels for statistics.** Rejected: heavy dependencies for a few small,
  well-tested functions.
