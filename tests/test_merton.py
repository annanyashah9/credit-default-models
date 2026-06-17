"""Tests for the Merton structural model (analytic + offline)."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from src.models.merton import (
    distance_to_default,
    merton_pd,
    naive_dd,
    solve_asset,
)

CFG = {"models": {"merton": {"solver_tol": 1e-12, "max_iter": 500}}}


def _forward_equity(V: float, sigma_V: float, F: float, r: float, T: float) -> tuple[float, float]:
    """Compute (E, sigma_E) from known asset (V, sigma_V) via the BSM equations."""
    d1 = (math.log(V / F) + (r + 0.5 * sigma_V**2) * T) / (sigma_V * math.sqrt(T))
    d2 = d1 - sigma_V * math.sqrt(T)
    E = V * norm.cdf(d1) - F * math.exp(-r * T) * norm.cdf(d2)
    sigma_E = (V / E) * norm.cdf(d1) * sigma_V
    return E, sigma_E


def test_solver_round_trip_recovers_assets() -> None:
    # Known asset value/vol -> forward to equity -> solve back -> must recover.
    V, sigma_V, F, r, T = 1000.0, 0.20, 600.0, 0.03, 1.0
    E, sigma_E = _forward_equity(V, sigma_V, F, r, T)
    V_hat, sigma_V_hat, converged = solve_asset(E, sigma_E, F, r, T, CFG)
    assert converged
    assert np.isclose(V_hat, V, rtol=1e-4)
    assert np.isclose(sigma_V_hat, sigma_V, rtol=1e-4)


def test_dd_decreases_with_leverage() -> None:
    # Holding assets fixed, a larger debt barrier lowers DD and raises PD.
    dd_low_lev = distance_to_default(1000.0, 400.0, 0.03, 0.2, 1.0)
    dd_high_lev = distance_to_default(1000.0, 900.0, 0.03, 0.2, 1.0)
    assert dd_high_lev < dd_low_lev
    assert merton_pd(dd_high_lev) > merton_pd(dd_low_lev)


def test_pd_increases_with_asset_vol() -> None:
    dd_lowvol = distance_to_default(1000.0, 600.0, 0.03, 0.15, 1.0)
    dd_highvol = distance_to_default(1000.0, 600.0, 0.03, 0.45, 1.0)
    assert merton_pd(dd_highvol) > merton_pd(dd_lowvol)


def test_pd_in_unit_interval() -> None:
    for dd in [-5.0, -1.0, 0.0, 1.0, 8.0]:
        p = merton_pd(dd)
        assert 0.0 <= p <= 1.0
    assert np.isclose(merton_pd(0.0), 0.5)


def test_naive_dd_matches_closed_form() -> None:
    E, sigma_E, F, r, T = 800.0, 0.30, 500.0, 0.03, 1.0
    sigma_D = 0.05 + 0.25 * sigma_E
    sigma_V = (E / (E + F)) * sigma_E + (F / (E + F)) * sigma_D
    V = E + F
    expected = (math.log(V / F) + (r - 0.5 * sigma_V**2) * T) / (sigma_V * math.sqrt(T))
    assert np.isclose(naive_dd(E, sigma_E, F, r, T), expected)


def test_invalid_inputs_return_nan_no_crash() -> None:
    # Missing / non-positive inputs must yield NaN, not raise.
    V, s, converged = solve_asset(float("nan"), 0.2, 600.0, 0.03, 1.0, CFG)
    assert math.isnan(V) and math.isnan(s) and converged is False
    assert math.isnan(solve_asset(1000.0, 0.0, 600.0, 0.03, 1.0, CFG)[0])
    assert math.isnan(naive_dd(-1.0, 0.2, 600.0, 0.03, 1.0))
    assert math.isnan(distance_to_default(1000.0, 0.0, 0.03, 0.2, 1.0))
    assert math.isnan(merton_pd(float("nan")))
