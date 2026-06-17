"""Structural model — Merton distance-to-default.

Treat equity as a European call option on firm assets (Merton 1974). Given observable
equity value E, equity volatility sigma_E, the default barrier F (face value of debt),
the risk-free rate r, and horizon T, solve the two Black-Scholes-Merton equations for the
two latent unknowns — asset value V and asset volatility sigma_V:

    E      = V*N(d1) - F*exp(-rT)*N(d2)
    sigma_E = (V/E)*N(d1)*sigma_V

with d1 = [ln(V/F) + (r + 0.5*sigma_V^2)T] / (sigma_V*sqrt(T)), d2 = d1 - sigma_V*sqrt(T).

The distance-to-default and the implied PD then follow in closed form. This module is
dual-purpose: it produces one of the three model PDs, and the distance-to-default it emits
is fed to the ML model as a feature.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import fsolve
from scipy.stats import norm

# Columns required from the feature panel to run the structural model.
_REQUIRED_INPUTS = ["equity_value", "equity_vol", "debt_face", "risk_free", "horizon_years"]

# Output columns of the Merton scores table.
MERTON_COLUMNS = [
    "cik",
    "obs_date",
    "asset_value",
    "asset_vol",
    "distance_to_default",
    "merton_pd",
    "dd_naive",
    "pd_naive",
    "solver_converged",
]


def _interim_dir(cfg: dict[str, Any]) -> Path:
    """Interim output directory, created if missing."""
    path = Path(cfg["paths"]["data_interim"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _d1_d2(V: float, F: float, r: float, sigma_V: float, T: float) -> tuple[float, float]:
    """Black-Scholes d1, d2 for assets V against barrier F."""
    d1 = (math.log(V / F) + (r + 0.5 * sigma_V**2) * T) / (sigma_V * math.sqrt(T))
    d2 = d1 - sigma_V * math.sqrt(T)
    return d1, d2


def _equity_residuals(
    x: np.ndarray, E: float, sigma_E: float, F: float, r: float, T: float
) -> list[float]:
    """Residuals of the two BSM equations, used by the solver. ``x = [V, sigma_V]``."""
    V, sigma_V = x
    # Keep the solver inside the valid region.
    if V <= 0 or sigma_V <= 0:
        return [1e6, 1e6]
    d1, d2 = _d1_d2(V, F, r, sigma_V, T)
    eq1 = V * norm.cdf(d1) - F * math.exp(-r * T) * norm.cdf(d2) - E
    eq2 = (V / E) * norm.cdf(d1) * sigma_V - sigma_E
    return [eq1, eq2]


def _valid_inputs(E: float, sigma_E: float, F: float, T: float) -> bool:
    """All structural inputs must be present and strictly positive."""
    vals = [E, sigma_E, F, T]
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals):
        return False
    return E > 0 and sigma_E > 0 and F > 0 and T > 0


def solve_asset(
    E: float, sigma_E: float, F: float, r: float, T: float, cfg: dict[str, Any]
) -> tuple[float, float, bool]:
    """Solve the 2x2 BSM system for asset value V and asset volatility sigma_V.

    Returns:
        ``(V, sigma_V, converged)``. On invalid inputs or solver failure, returns
        ``(nan, nan, False)`` — never raises.
    """
    if not _valid_inputs(E, sigma_E, F, T):
        return math.nan, math.nan, False

    merton_cfg = cfg.get("models", {}).get("merton", {})
    tol = float(merton_cfg.get("solver_tol", 1e-8))
    max_iter = int(merton_cfg.get("max_iter", 200))

    # Sensible initial guess: assets ~ equity + debt; asset vol scaled down by leverage.
    x0 = np.array([E + F, sigma_E * E / (E + F)])
    try:
        sol, info, ier, _msg = fsolve(
            _equity_residuals, x0, args=(E, sigma_E, F, r, T),
            full_output=True, xtol=tol, maxfev=max_iter * 10,
        )
    except Exception:  # noqa: BLE001 - any numerical failure is a non-solution
        return math.nan, math.nan, False

    V, sigma_V = float(sol[0]), float(sol[1])
    converged = bool(ier == 1) and V > 0 and sigma_V > 0
    if not converged:
        return math.nan, math.nan, False
    return V, sigma_V, True


def distance_to_default(V: float, F: float, r: float, sigma_V: float, T: float) -> float:
    """Merton distance-to-default (risk-neutral drift = r).

    ``DD = [ln(V/F) + (r - 0.5*sigma_V^2)T] / (sigma_V*sqrt(T))``.
    """
    if any(x is None or (isinstance(x, float) and math.isnan(x)) for x in (V, F, sigma_V, T)):
        return math.nan
    if V <= 0 or F <= 0 or sigma_V <= 0 or T <= 0:
        return math.nan
    return (math.log(V / F) + (r - 0.5 * sigma_V**2) * T) / (sigma_V * math.sqrt(T))


def merton_pd(dd: float) -> float:
    """Implied probability of default ``N(-DD)``, clipped to [0, 1]."""
    if dd is None or (isinstance(dd, float) and math.isnan(dd)):
        return math.nan
    return float(min(1.0, max(0.0, norm.cdf(-dd))))


def naive_dd(E: float, sigma_E: float, F: float, r: float, T: float) -> float:
    """Naive distance-to-default (Bharath & Shumway 2008) — closed form, no solving.

    Approximates asset value as ``E + F`` and asset volatility as a debt/equity-weighted
    blend, with debt volatility proxied by ``0.05 + 0.25*sigma_E``.
    """
    if not _valid_inputs(E, sigma_E, F, T):
        return math.nan
    sigma_D = 0.05 + 0.25 * sigma_E
    sigma_V = (E / (E + F)) * sigma_E + (F / (E + F)) * sigma_D
    V = E + F
    return (math.log(V / F) + (r - 0.5 * sigma_V**2) * T) / (sigma_V * math.sqrt(T))


def compute_merton(panel: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute Merton DtD/PD for every panel row with complete structural inputs.

    Rows missing any input (e.g. delisted firms with no prices) are skipped — they form the
    portion of the panel outside Merton's price-covered subset.

    Args:
        panel: Feature panel with the :data:`_REQUIRED_INPUTS` columns plus ``cik``/``obs_date``.
        cfg: Project configuration.

    Returns:
        DataFrame with :data:`MERTON_COLUMNS`, one row per scored (cik, obs_date).
    """
    total = len(panel)
    have = panel.dropna(subset=_REQUIRED_INPUTS)

    rows: list[dict[str, Any]] = []
    for _, row in have.iterrows():
        E = float(row["equity_value"])
        sigma_E = float(row["equity_vol"])
        F = float(row["debt_face"])
        r = float(row["risk_free"])
        T = float(row["horizon_years"])

        V, sigma_V, converged = solve_asset(E, sigma_E, F, r, T, cfg)
        if converged:
            dd = distance_to_default(V, F, r, sigma_V, T)
        else:
            dd = math.nan
        dd_naive = naive_dd(E, sigma_E, F, r, T)

        rows.append(
            {
                "cik": row["cik"],
                "obs_date": row["obs_date"],
                "asset_value": V,
                "asset_vol": sigma_V,
                "distance_to_default": dd,
                "merton_pd": merton_pd(dd),
                "dd_naive": dd_naive,
                "pd_naive": merton_pd(dd_naive),
                "solver_converged": converged,
            }
        )

    out = pd.DataFrame(rows, columns=MERTON_COLUMNS)
    scored = int(out["distance_to_default"].notna().sum())
    print(
        f"Merton: scored {len(out)}/{total} panel rows have inputs; "
        f"{scored} solved (converged). Price-covered subset = {len(out)/total:.0%}"
        if total else "Merton: empty panel."
    )
    return out


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    panel = pd.read_parquet(_interim_dir(cfg) / "feature_panel.parquet")
    scores = compute_merton(panel, cfg)
    out_path = _interim_dir(cfg) / "merton_scores.parquet"
    scores.to_parquet(out_path, index=False)
    print(f"Wrote Merton scores to {out_path}")
