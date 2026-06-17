"""Tests for accounting-ratio computation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.build_features import compute_ratios


def _fin() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cik": ["0000000001", "0000000002"],
            "obs_date": [pd.Timestamp("2020-06-30")] * 2,
            "Assets": [1000.0, 0.0],  # second firm has zero assets -> divide-by-zero guard
            "Liabilities": [600.0, 50.0],
            "LiabilitiesCurrent": [200.0, 10.0],
            "NetIncomeLoss": [100.0, 5.0],
            "Revenues": [800.0, 20.0],
            "OperatingIncomeLoss": [150.0, 8.0],
            "RetainedEarningsAccumulatedDeficit": [300.0, -5.0],
        }
    )


def test_ratio_values() -> None:
    out = compute_ratios(_fin())
    r0 = out.iloc[0]
    assert r0["roa"] == 0.1
    assert r0["leverage"] == 0.6
    assert r0["re_ta"] == 0.3
    assert r0["ebit_ta"] == 0.15
    assert r0["sales_ta"] == 0.8
    assert r0["curr_liab_ta"] == 0.2
    assert np.isclose(r0["log_assets"], np.log(1000.0))


def test_zero_assets_yields_nan_not_error() -> None:
    out = compute_ratios(_fin())
    r1 = out.iloc[1]
    for col in ["roa", "leverage", "re_ta", "ebit_ta", "sales_ta", "curr_liab_ta", "log_assets"]:
        assert pd.isna(r1[col])


def test_revenue_coalesces_across_tag_variants() -> None:
    # Firm A reports only the ASC 606 tag; firm B reports both -> legacy "Revenues" wins.
    fin = pd.DataFrame(
        {
            "cik": ["A", "B"],
            "obs_date": [pd.Timestamp("2020-06-30")] * 2,
            "Assets": [1000.0, 1000.0],
            "Liabilities": [600.0, 600.0],
            "LiabilitiesCurrent": [200.0, 200.0],
            "NetIncomeLoss": [100.0, 100.0],
            "OperatingIncomeLoss": [150.0, 150.0],
            "RetainedEarningsAccumulatedDeficit": [300.0, 300.0],
            "Revenues": [np.nan, 800.0],
            "RevenueFromContractWithCustomerExcludingAssessedTax": [500.0, 900.0],
        }
    )
    out = compute_ratios(fin)
    assert out.iloc[0]["sales_ta"] == 0.5  # firm A: from the ASC 606 tag
    assert out.iloc[1]["sales_ta"] == 0.8  # firm B: legacy "Revenues" takes priority
