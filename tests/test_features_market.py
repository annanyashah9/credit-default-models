"""Tests for market features (volatility and trailing return)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.build_features import market_features

CFG = {"features": {"vol_window_days": 252, "return_window_days": 5}}


def _prices() -> pd.DataFrame:
    # 10 business days; include one row after the obs date that must be ignored.
    dates = pd.bdate_range("2020-06-16", periods=12)
    close = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 200, 300]
    return pd.DataFrame(
        {
            "cik": ["A"] * 12,
            "ticker": ["AAA"] * 12,
            "date": dates,
            "close": close,
            "adj_close": close,
            "volume": [1] * 12,
        }
    )


def test_last_close_is_as_of_obs_date() -> None:
    # Business days run Tue 2020-06-16 ... the 10th is Mon 2020-06-29 (close 109).
    # The 200/300 spike bars (2020-06-30, 2020-07-01) come later and must be excluded.
    obs = pd.Timestamp("2020-06-29")
    out = market_features(_prices(), [obs], CFG)
    row = out.iloc[0]
    assert row["last_close"] == 109.0


def test_trailing_return_uses_window() -> None:
    obs = pd.Timestamp("2020-06-29")
    out = market_features(_prices(), [obs], CFG)
    row = out.iloc[0]
    # window=5: last (109) vs 5 business days prior (104) -> 109/104 - 1.
    assert np.isclose(row["trailing_return"], 109 / 104 - 1)


def test_equity_vol_is_finite_and_positive() -> None:
    obs = pd.Timestamp("2020-06-29")
    out = market_features(_prices(), [obs], CFG)
    row = out.iloc[0]
    assert np.isfinite(row["equity_vol"])
    assert row["equity_vol"] > 0
