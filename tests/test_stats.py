from __future__ import annotations

import pytest

from sanad.stats import bootstrap_mean, cohen_kappa, paired_bootstrap_delta, wilson_interval


def test_cohen_kappa_hand_computed() -> None:
    a = [1, 1, 0, 0, 1, 0, 1, 1, 0, 1]
    b = [1, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    # p_o = 7/10; p_e = (6*5 + 4*5) / 100 = 0.5; kappa = (0.7 - 0.5) / 0.5 = 0.4
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_cohen_kappa_edge_cases() -> None:
    assert cohen_kappa(["x", "y"], ["x", "y"]) == 1.0
    assert cohen_kappa(["x", "x"], ["x", "x"]) == 1.0  # single shared label
    assert cohen_kappa(["x", "y"], ["y", "x"]) == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="same number"):
        cohen_kappa([1], [1, 2])
    with pytest.raises(ValueError, match="zero items"):
        cohen_kappa([], [])


def test_wilson_interval_known_values() -> None:
    zero = wilson_interval(0, 10)
    assert zero.value == 0.0
    assert zero.low == 0.0
    assert zero.high == pytest.approx(0.2775, abs=1e-4)
    half = wilson_interval(5, 10)
    assert half.low == pytest.approx(0.2366, abs=1e-4)
    assert half.high == pytest.approx(0.7634, abs=1e-4)
    with pytest.raises(ValueError, match="positive"):
        wilson_interval(0, 0)
    with pytest.raises(ValueError, match="between"):
        wilson_interval(3, 2)


def test_bootstrap_is_seeded_and_brackets_mean() -> None:
    values = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    first = bootstrap_mean(values, seed=7)
    assert first == bootstrap_mean(values, seed=7)
    assert first.value == pytest.approx(0.625)
    assert first.low <= first.value <= first.high
    assert first.n == 8
    assert str(first).startswith("0.625 [")
    constant = bootstrap_mean([0.3] * 5)
    assert (constant.low, constant.high) == pytest.approx((0.3, 0.3))
    with pytest.raises(ValueError, match="empty"):
        bootstrap_mean([])


def test_paired_bootstrap_delta() -> None:
    delta = paired_bootstrap_delta([1.0, 0.0, 1.0], [1.0, 1.0, 1.0], seed=1)
    assert delta.value == pytest.approx(-1 / 3)
    with pytest.raises(ValueError, match="equal length"):
        paired_bootstrap_delta([1.0], [1.0, 0.0])
