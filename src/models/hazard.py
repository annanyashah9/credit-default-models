"""Reduced-form hazard model — discrete-time, Shumway-style.

Shumway (2001) showed that a discrete-time hazard model is a pooled logit in which each
firm-period is one observation and the outcome is default within the horizon. Our annual
feature panel already has that shape (one row per (cik, obs_date), a 12-month label, firms
exiting after default), so this model is a logistic hazard fit on the panel — trained
out-of-time and evaluated on later years.

Per the project's free-data constraint, the covariates are accounting-only (the price-free
subset of the Shumway/Altman variables), so the defaulted and non-defaulted classes are
sourced identically and there is no survivorship/missing-price proxy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.models._dataset import split_out_of_time

# Accounting-only covariates (already winsorized in the features stage).
HAZARD_FEATURES = [
    "roa",
    "leverage",
    "re_ta",
    "ebit_ta",
    "sales_ta",
    "curr_liab_ta",
    "log_assets",
]


def _interim_dir(cfg: dict[str, Any]) -> Path:
    """Interim output directory, created if missing."""
    path = Path(cfg["paths"]["data_interim"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def prepare_design(
    train: pd.DataFrame, test: pd.DataFrame, features: list[str] = HAZARD_FEATURES
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.Series]]:
    """Build standardized design matrices, fitting all statistics on train only.

    Missing features are imputed with the **train** median, then standardized with the
    **train** mean/std, and the same statistics are applied to test (no lookahead leakage).

    Returns:
        ``(X_train, X_test, params)`` where ``params`` holds the train ``median``, ``mean``,
        ``std`` Series used for the transform.
    """
    med = train[features].median()
    tr = train[features].fillna(med)
    te = test[features].fillna(med)

    mean = tr.mean()
    std = tr.std(ddof=0).replace(0, 1.0)  # guard constant columns

    # Standardize, then neutralize any residual NaN/inf (e.g. a feature that is entirely
    # missing in the train slice, leaving a NaN median) to 0 — the standardized mean.
    def _standardize(frame: pd.DataFrame) -> pd.DataFrame:
        z = (frame - mean) / std
        return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    X_train = _standardize(tr)
    X_test = _standardize(te)
    params = {"median": med, "mean": mean, "std": std}
    return X_train, X_test, params


def fit_hazard(X_train: pd.DataFrame, y_train: pd.Series, cfg: dict[str, Any]):
    """Fit the discrete-time hazard (logit) with an intercept.

    Uses statsmodels ``Logit`` MLE for an interpretable coefficient table (signs, std errors,
    p-values). Falls back to an L2-regularized fit if the MLE fails to converge (e.g. quasi-
    separation), honoring ``models.hazard.regularization``.

    Returns:
        The fitted statsmodels results object.
    """
    max_iter = int(cfg.get("models", {}).get("hazard", {}).get("max_iter", 1000))
    X = sm.add_constant(X_train, has_constant="add")
    model = sm.Logit(y_train.astype(float).to_numpy(), X.to_numpy())
    try:
        result = model.fit(method="newton", maxiter=max_iter, disp=False)
        if not np.all(np.isfinite(result.params)):
            raise ValueError("non-finite coefficients")
        return result
    except Exception:  # noqa: BLE001 - fall back to L2 on separation/convergence failure
        return model.fit_regularized(alpha=1.0, L1_wt=0.0, maxiter=max_iter, disp=False)


def predict_pd(result, X: pd.DataFrame) -> np.ndarray:
    """Predicted 12-month default probabilities for design matrix ``X``."""
    Xc = sm.add_constant(X, has_constant="add")
    return np.asarray(result.predict(Xc.to_numpy()), dtype=float)


def run_hazard(cfg: dict[str, Any], panel: pd.DataFrame | None = None) -> Path:
    """Train the hazard model out-of-time and write its scores and coefficients.

    Args:
        cfg: Project configuration.
        panel: Optional feature panel; loaded from ``feature_panel.parquet`` if omitted.

    Returns:
        Path to the written ``hazard_scores.parquet``.
    """
    if panel is None:
        panel = pd.read_parquet(_interim_dir(cfg) / "feature_panel.parquet")

    labeled = panel[panel["label"].notna()].copy()
    labeled["label"] = labeled["label"].astype(int)

    train, test = split_out_of_time(labeled, cfg)
    X_train, X_test, _ = prepare_design(train, test)
    y_train = train["label"]

    result = fit_hazard(X_train, y_train, cfg)

    parts = []
    for name, part, X in [("train", train, X_train), ("test", test, X_test)]:
        out = part[["cik", "obs_date", "label"]].copy()
        out["hazard_pd"] = predict_pd(result, X)
        out["split"] = name
        parts.append(out)
    scores = pd.concat(parts, ignore_index=True)[["cik", "obs_date", "hazard_pd", "label", "split"]]

    coefs = pd.DataFrame(
        {"feature": ["const", *HAZARD_FEATURES], "coef": np.asarray(result.params, dtype=float)}
    )

    print(
        f"Hazard: train n={len(train)} (defaults={int(train['label'].sum())}), "
        f"test n={len(test)} (defaults={int(test['label'].sum())})."
    )
    print(coefs.to_string(index=False))

    out_path = _interim_dir(cfg) / "hazard_scores.parquet"
    scores.to_parquet(out_path, index=False)
    coefs.to_parquet(_interim_dir(cfg) / "hazard_coefficients.parquet", index=False)
    return out_path


if __name__ == "__main__":
    from src.config import load_config

    out = run_hazard(load_config())
    print(f"Wrote hazard scores to {out}")
