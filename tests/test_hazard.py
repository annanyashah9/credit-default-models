"""Tests for the reduced-form hazard model (offline, synthetic)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.hazard import (
    HAZARD_FEATURES,
    fit_hazard,
    predict_pd,
    prepare_design,
    run_hazard,
    split_out_of_time,
)

CFG = {
    "split": {"train_test_cutoff": "2018-12-31"},
    "models": {"hazard": {"max_iter": 1000}},
}


def _synthetic_panel(n: int = 600) -> pd.DataFrame:
    """Panel where default probability rises with leverage; other features are noise."""
    rng = np.random.default_rng(0)
    years = rng.choice([2015, 2016, 2017, 2018, 2019, 2020], n)
    lev = rng.normal(0.0, 1.0, n)
    prob = 1.0 / (1.0 + np.exp(-(-2.0 + 2.0 * lev)))
    label = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame(
        {
            "cik": [f"{i:010d}" for i in range(n)],
            "obs_date": pd.to_datetime([f"{y}-06-30" for y in years]),
            "label": label,
        }
    )
    for f in HAZARD_FEATURES:
        df[f] = rng.normal(0.0, 1.0, n)
    df["leverage"] = lev  # the true driver
    return df


def test_split_is_out_of_time() -> None:
    panel = _synthetic_panel()
    train, test = split_out_of_time(panel, CFG)
    assert (pd.to_datetime(train["obs_date"]) <= pd.Timestamp("2018-12-31")).all()
    assert (pd.to_datetime(test["obs_date"]) > pd.Timestamp("2018-12-31")).all()
    assert len(train) + len(test) == len(panel)


def test_prepare_design_uses_train_stats_on_test() -> None:
    # roa: train mean 4, popstd 1.632993; test value 10 must standardize with TRAIN stats.
    base = {f: [0.0, 0.0, 0.0] for f in HAZARD_FEATURES}
    train = pd.DataFrame({**base, "obs_date": pd.to_datetime(["2016-06-30"] * 3)})
    train["roa"] = [2.0, 4.0, 6.0]
    test = pd.DataFrame({**{f: [0.0] for f in HAZARD_FEATURES}, "obs_date": pd.to_datetime(["2019-06-30"])})
    test["roa"] = [10.0]

    X_train, X_test, params = prepare_design(train, test)
    assert np.isclose(params["mean"]["roa"], 4.0)
    assert np.isclose(X_test["roa"].iloc[0], (10.0 - 4.0) / np.std([2, 4, 6]))
    assert np.isclose(X_train["roa"].mean(), 0.0)  # train standardized to ~zero mean


def test_leverage_coefficient_positive_and_ranks_defaulters() -> None:
    panel = _synthetic_panel()
    train, test = split_out_of_time(panel, CFG)
    X_train, X_test, _ = prepare_design(train, test)
    result = fit_hazard(X_train, train["label"], CFG)

    # params order: [const, *HAZARD_FEATURES]; leverage is index 2.
    assert result.params[2] > 0
    pd_test = predict_pd(result, X_test)
    assert ((pd_test >= 0) & (pd_test <= 1)).all()
    assert pd_test[test["label"].to_numpy() == 1].mean() > pd_test[test["label"].to_numpy() == 0].mean()


def test_run_hazard_drops_unlabeled_and_writes(tmp_path: Path) -> None:
    panel = _synthetic_panel()
    panel.loc[panel.index[:20], "label"] = np.nan  # unlabeled rows must be excluded
    cfg = {**CFG, "paths": {"data_interim": str(tmp_path)}}

    out = run_hazard(cfg, panel=panel)
    scores = pd.read_parquet(out)
    assert list(scores.columns) == ["cik", "obs_date", "hazard_pd", "label", "split"]
    assert len(scores) == int(panel["label"].notna().sum())
    assert set(scores["split"]) == {"train", "test"}
    assert (tmp_path / "hazard_coefficients.parquet").is_file()
