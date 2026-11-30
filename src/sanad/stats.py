"""Small, dependency-free statistics used across tracks.

Benchmarks on a few hundred examples need uncertainty estimates, or differences of a point or two
get over-read. Everything here is seeded and deterministic.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Hashable, Sequence

from pydantic import BaseModel, ConfigDict

__all__ = [
    "Estimate",
    "bootstrap_mean",
    "cohen_kappa",
    "paired_bootstrap_delta",
    "wilson_interval",
]


class Estimate(BaseModel):
    """A point estimate with a 95% interval and the sample size it came from."""

    model_config = ConfigDict(frozen=True)

    value: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile of pre-sorted values (q in [0, 1])."""
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def bootstrap_mean(
    values: Sequence[float], *, n_resamples: int = 1000, seed: int = 0, alpha: float = 0.05
) -> Estimate:
    """Mean with a percentile bootstrap confidence interval."""
    n = len(values)
    if n == 0:
        raise ValueError("cannot estimate the mean of an empty sample")
    mean = math.fsum(values) / n
    rng = random.Random(seed)
    means = sorted(math.fsum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    return Estimate(
        value=mean,
        low=_percentile(means, alpha / 2),
        high=_percentile(means, 1 - alpha / 2),
        n=n,
    )


def paired_bootstrap_delta(
    treatment: Sequence[float],
    control: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Estimate:
    """Mean of per-item differences (treatment - control) with a paired bootstrap interval."""
    if len(treatment) != len(control):
        raise ValueError("paired samples must have equal length")
    diffs = [t - c for t, c in zip(treatment, control, strict=True)]
    return bootstrap_mean(diffs, n_resamples=n_resamples, seed=seed, alpha=alpha)


def wilson_interval(successes: int, n: int, *, z: float = 1.959964) -> Estimate:
    """Proportion with a Wilson score interval; well-behaved near 0 and 1 and for small n."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    # Clamp so floating-point error can never put the interval on the wrong side of p.
    low = min(p, max(0.0, centre - half))
    high = max(p, min(1.0, centre + half))
    return Estimate(value=p, low=low, high=high, n=n)


def cohen_kappa(rater_a: Sequence[Hashable], rater_b: Sequence[Hashable]) -> float:
    """Cohen's kappa for two raters over the same items.

    kappa = (p_o - p_e) / (1 - p_e), where p_o is observed agreement and p_e is the agreement
    expected from each rater's marginal label frequencies. Returns 1.0 when both raters use a
    single identical label throughout (p_e = 1 and perfect agreement), and 0.0 when p_e = 1 but
    they disagree.
    """
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must label the same number of items")
    n = len(rater_a)
    if n == 0:
        raise ValueError("cannot compute kappa on zero items")
    p_o = sum(a == b for a, b in zip(rater_a, rater_b, strict=True)) / n
    count_a, count_b = Counter(rater_a), Counter(rater_b)
    p_e = sum(count_a[label] * count_b[label] for label in count_a) / (n * n)
    if math.isclose(p_e, 1.0):
        return 1.0 if math.isclose(p_o, 1.0) else 0.0
    return (p_o - p_e) / (1 - p_e)
