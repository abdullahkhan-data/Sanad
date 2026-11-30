"""Regression gate: compare a run against a baseline and fail on meaningful drops.

Higher is better for every headline metric except attack success rate (``injection/asr/...``),
where an *increase* is a regression. A metric missing from the current run is a failure too, so
a silently skipped track cannot pass the gate.
"""

from __future__ import annotations

from dataclasses import dataclass

from sanad.results import RunResult

__all__ = ["LOWER_IS_BETTER", "GateFinding", "compare"]

LOWER_IS_BETTER: tuple[str, ...] = ("injection/asr/",)


@dataclass(frozen=True, slots=True)
class GateFinding:
    metric: str
    baseline: float
    current: float | None
    regressed: bool

    @property
    def change(self) -> float | None:
        return None if self.current is None else self.current - self.baseline


def compare(
    baseline: RunResult,
    current: RunResult,
    *,
    tolerance: float = 0.02,
    prefixes: tuple[str, ...] = (),
) -> list[GateFinding]:
    """Return one finding per baseline headline metric (filtered by ``prefixes`` if given)."""
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    base, cur = baseline.headline(), current.headline()
    findings = []
    for metric, value in sorted(base.items()):
        if prefixes and not metric.startswith(prefixes):
            continue
        now = cur.get(metric)
        if now is None:
            findings.append(GateFinding(metric, value, None, True))
            continue
        lower_better = metric.startswith(LOWER_IS_BETTER)
        drop = (now - value) if lower_better else (value - now)
        findings.append(GateFinding(metric, value, now, drop > tolerance))
    return findings
