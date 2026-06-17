"""Tests for the shared metrics harness (analytic + offline)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    calibration,
    discrimination,
    evaluate_scores,
    reliability_table,
    summarize,
)


def test_perfect_ranking() -> None:
    d = discrimination([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert np.isclose(d["auc"], 1.0)
    assert np.isclose(d["gini"], 1.0)
    assert np.isclose(d["ks"], 1.0)


def test_gini_is_two_auc_minus_one() -> None:
    y = [0, 1, 0, 1, 0, 1, 0, 0]
    p = [0.2, 0.6, 0.3, 0.9, 0.1, 0.4, 0.5, 0.15]
    d = discrimination(y, p)
    assert np.isclose(d["gini"], 2 * d["auc"] - 1)


def test_constant_prediction_auc_half() -> None:
    d = discrimination([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])
    assert np.isclose(d["auc"], 0.5)


def test_brier_matches_mse() -> None:
    c = calibration([0, 1], [0.2, 0.7])
    assert np.isclose(c["brier"], (0.2**2 + 0.3**2) / 2)


def test_reliability_table_bins() -> None:
    tbl = reliability_table([0, 0, 1, 1], [0.05, 0.15, 0.85, 0.95], n_bins=10)
    assert tbl["count"].sum() == 4
    # Two low-prob bins are all negatives, two high-prob bins all positives.
    assert (tbl[tbl["mean_pred"] < 0.5]["frac_pos"] == 0).all()
    assert (tbl[tbl["mean_pred"] > 0.5]["frac_pos"] == 1).all()


def test_degenerate_no_positives_is_nan_not_error() -> None:
    s = summarize([0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4])
    assert s["n"] == 4 and s["n_pos"] == 0
    assert np.isnan(s["auc"]) and np.isnan(s["gini"]) and np.isnan(s["ks"])
    # Brier still defined for a one-class set.
    assert np.isclose(s["brier"], np.mean(np.array([0.1, 0.2, 0.3, 0.4]) ** 2))


def test_evaluate_scores_filters_split_and_drops_na() -> None:
    df = pd.DataFrame(
        {
            "label": [0, 1, 0, 1, np.nan],
            "p": [0.1, 0.9, 0.2, 0.8, 0.5],
            "split": ["train", "train", "test", "test", "test"],
        }
    )
    s = evaluate_scores(df, "p", split="test")
    assert s["n"] == 2  # two test rows with non-null label
    assert s["n_pos"] == 1
