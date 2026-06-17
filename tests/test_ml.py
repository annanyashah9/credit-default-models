"""Tests for the LightGBM model (two views, offline synthetic)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.ml import (
    ACCOUNTING_FEATURES,
    FULL_FEATURES,
    SCORE_COLUMNS,
    run_ml,
    run_view,
    temporal_valid_split,
)

CFG = {
    "split": {"train_test_cutoff": "2018-12-31"},
    "models": {
        "ml": {
            "objective": "binary",
            "learning_rate": 0.05,
            "num_leaves": 15,
            "max_depth": -1,
            "n_estimators": 200,
            "min_child_samples": 10,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "scale_pos_weight": None,
            "early_stopping_rounds": 20,
            "random_state": 42,
        }
    },
}


def _synthetic_panel(n: int = 900) -> pd.DataFrame:
    """Panel where default rises with leverage; ~60% of rows are price-covered."""
    rng = np.random.default_rng(7)
    years = rng.choice([2014, 2015, 2016, 2017, 2018, 2019, 2020], n)
    lev = rng.normal(0.0, 1.0, n)
    prob = 1.0 / (1.0 + np.exp(-(-2.0 + 1.8 * lev)))
    label = (rng.random(n) < prob).astype(float)

    df = pd.DataFrame(
        {
            "cik": [f"{i:010d}" for i in range(n)],
            "obs_date": pd.to_datetime([f"{y}-06-30" for y in years]),
            "label": label,
        }
    )
    for f in ACCOUNTING_FEATURES:
        df[f] = rng.normal(0.0, 1.0, n)
    df["leverage"] = lev

    # Price coverage for ~60% of rows; market + DtD carry signal there, NaN elsewhere.
    covered = rng.random(n) < 0.6
    df["equity_vol"] = np.where(covered, np.abs(rng.normal(0.3, 0.1, n)), np.nan)
    df["trailing_return"] = np.where(covered, rng.normal(0.0, 0.2, n), np.nan)
    df["equity_value"] = np.where(covered, np.abs(rng.normal(1e9, 5e8, n)), np.nan)
    df["distance_to_default"] = np.where(covered, -lev + rng.normal(0, 0.3, n), np.nan)
    return df


def test_full_features_include_merton_dtd() -> None:
    assert "distance_to_default" in FULL_FEATURES
    assert set(ACCOUNTING_FEATURES).issubset(set(FULL_FEATURES))


def test_temporal_valid_is_last_train_year_no_leakage() -> None:
    panel = _synthetic_panel()
    train = panel[pd.to_datetime(panel["obs_date"]) <= pd.Timestamp("2018-12-31")].copy()
    train["label"] = train["label"].astype(int)
    fit, valid = temporal_valid_split(train, CFG)
    assert not valid.empty
    assert (pd.to_datetime(valid["obs_date"]) == pd.Timestamp("2018-06-30")).all()
    assert (pd.to_datetime(fit["obs_date"]) < pd.Timestamp("2018-06-30")).all()
    assert (pd.to_datetime(valid["obs_date"]) <= pd.Timestamp("2018-12-31")).all()  # never test


def test_both_views_rank_defaulters_and_bound_pd() -> None:
    panel = _synthetic_panel()
    for features, view in [(ACCOUNTING_FEATURES, "accounting"), (FULL_FEATURES, "full")]:
        scores, imp = run_view(panel, features, view, CFG)
        test = scores[scores["split"] == "test"]
        assert ((test["ml_pd"] >= 0) & (test["ml_pd"] <= 1)).all()
        md = test[test["label"] == 1]["ml_pd"].mean()
        mn = test[test["label"] == 0]["ml_pd"].mean()
        assert md > mn  # defaulters ranked higher
        assert list(imp.columns) == ["view", "feature", "importance"]


def test_full_view_restricted_to_price_covered_subset() -> None:
    panel = _synthetic_panel()
    acc, _ = run_view(panel, ACCOUNTING_FEATURES, "accounting", CFG)
    full, _ = run_view(panel, FULL_FEATURES, "full", CFG)
    covered = panel.dropna(subset=FULL_FEATURES)
    assert len(full) == len(covered)        # only price-covered rows scored
    assert len(full) < len(acc)             # strict subset of the full sample


def test_determinism_same_seed(tmp_path: Path) -> None:
    panel = _synthetic_panel()
    s1, _ = run_view(panel, ACCOUNTING_FEATURES, "accounting", CFG)
    s2, _ = run_view(panel, ACCOUNTING_FEATURES, "accounting", CFG)
    assert np.allclose(s1["ml_pd"].to_numpy(), s2["ml_pd"].to_numpy())


def test_run_ml_writes_both_views(tmp_path: Path) -> None:
    panel = _synthetic_panel()
    cfg = {**CFG, "paths": {"data_interim": str(tmp_path)}}
    out = run_ml(cfg, panel=panel)
    scores = pd.read_parquet(out)
    assert list(scores.columns) == SCORE_COLUMNS
    assert set(scores["view"]) == {"accounting", "full"}
    assert (tmp_path / "ml_importances.parquet").is_file()
