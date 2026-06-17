"""Tests for the point-in-time core: observation grid and leakage-safe selection."""

from __future__ import annotations

import pandas as pd

from src.features.build_features import observation_dates, point_in_time_financials

CFG = {
    "features": {
        "obs_month_day": "06-30",
        "start_year": 2018,
        "min_annual_period_days": 300,
    },
    "split": {"label_coverage_end": "2022-12-31"},
    "horizon": {"default_months": 12},
}


def test_observation_dates_respect_coverage_and_horizon() -> None:
    dates = observation_dates(CFG)
    # 2018..2021 mid-years all have a 12-mo window ending <= 2022-12-31; 2022 does not.
    assert dates[0] == pd.Timestamp("2018-06-30")
    assert dates[-1] == pd.Timestamp("2021-06-30")
    assert pd.Timestamp("2022-06-30") not in dates


def _facts() -> pd.DataFrame:
    # Apple-like CIK with two annual Assets filings plus a restatement, and one flow.
    return pd.DataFrame(
        [
            # FY2019 Assets, filed before the 2020 obs date.
            {"cik": "0000000001", "concept": "Assets", "start": None, "end": "2019-12-31",
             "val": 1000, "filed": "2020-02-15"},
            # Restatement of FY2019 Assets, filed AFTER the 2020 obs date -> must be ignored.
            {"cik": "0000000001", "concept": "Assets", "start": None, "end": "2019-12-31",
             "val": 9999, "filed": "2020-09-01"},
            # FY2020 Assets, filed after the 2020 obs date -> must be ignored at 2020-06-30.
            {"cik": "0000000001", "concept": "Assets", "start": None, "end": "2020-12-31",
             "val": 1200, "filed": "2021-02-15"},
            # Annual flow (365 days) -> kept.
            {"cik": "0000000001", "concept": "NetIncomeLoss", "start": "2019-01-01",
             "end": "2019-12-31", "val": 100, "filed": "2020-02-15"},
            # Quarterly flow (90 days) -> dropped as non-annual.
            {"cik": "0000000001", "concept": "NetIncomeLoss", "start": "2019-10-01",
             "end": "2019-12-31", "val": 30, "filed": "2020-02-15"},
        ]
    )


def test_no_lookahead_uses_only_filed_on_or_before_obs() -> None:
    out = point_in_time_financials(_facts(), [pd.Timestamp("2020-06-30")], CFG)
    row = out[out["cik"] == "0000000001"].iloc[0]
    # FY2019 value (filed 2020-02-15) is used; the later restatement and FY2020 are excluded.
    assert row["Assets"] == 1000
    assert row["Assets"] != 9999
    assert row["Assets"] != 1200


def test_restatement_uses_latest_filed_within_window() -> None:
    # By the 2021 obs date the FY2019 restatement (filed 2020-09-01) is the latest for FY2019,
    # but FY2020 (end 2020-12-31) is now the most recent period and should win.
    out = point_in_time_financials(_facts(), [pd.Timestamp("2021-06-30")], CFG)
    row = out[out["cik"] == "0000000001"].iloc[0]
    assert row["Assets"] == 1200


def test_flow_keeps_annual_drops_quarterly() -> None:
    out = point_in_time_financials(_facts(), [pd.Timestamp("2020-06-30")], CFG)
    row = out[out["cik"] == "0000000001"].iloc[0]
    assert row["NetIncomeLoss"] == 100  # annual kept, quarterly (30) dropped


def test_retained_earnings_kept_as_instant_stock() -> None:
    # RetainedEarnings is a balance-sheet instant (no start) -> must be kept as a stock,
    # not dropped by the annual-flow filter.
    facts = pd.DataFrame(
        [
            {"cik": "0000000002", "concept": "RetainedEarningsAccumulatedDeficit",
             "start": None, "end": "2019-12-31", "val": 500, "filed": "2020-02-15"},
        ]
    )
    out = point_in_time_financials(facts, [pd.Timestamp("2020-06-30")], CFG)
    row = out[out["cik"] == "0000000002"].iloc[0]
    assert row["RetainedEarningsAccumulatedDeficit"] == 500
