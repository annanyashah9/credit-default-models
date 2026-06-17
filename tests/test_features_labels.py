"""Tests for label assignment and post-default panel exit."""

from __future__ import annotations

import warnings

import pandas as pd

from src.features.build_features import assign_labels

CFG = {"horizon": {"default_months": 12}}


def _panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cik": ["A", "A", "B", "C"],
            "obs_date": [
                pd.Timestamp("2019-06-30"),  # A: default within next 12 mo -> 1
                pd.Timestamp("2020-06-30"),  # A: after its default -> dropped
                pd.Timestamp("2019-06-30"),  # B: default is >12 mo away -> 0
                pd.Timestamp("2019-06-30"),  # C: never defaults -> 0
            ],
        }
    )


def _defaults() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cik": ["A", "B"],
            "default_date": [pd.Timestamp("2020-01-15"), pd.Timestamp("2021-03-01")],
        }
    )


def test_label_within_horizon() -> None:
    out = assign_labels(_panel(), _defaults(), CFG)
    a = out[(out["cik"] == "A") & (out["obs_date"] == pd.Timestamp("2019-06-30"))].iloc[0]
    assert a["label"] == 1


def test_post_default_rows_dropped() -> None:
    out = assign_labels(_panel(), _defaults(), CFG)
    # A's 2020-06-30 observation is after its 2020-01-15 default -> removed.
    assert not (
        (out["cik"] == "A") & (out["obs_date"] == pd.Timestamp("2020-06-30"))
    ).any()


def test_default_beyond_horizon_is_zero() -> None:
    out = assign_labels(_panel(), _defaults(), CFG)
    b = out[out["cik"] == "B"].iloc[0]
    c = out[out["cik"] == "C"].iloc[0]
    assert b["label"] == 0  # default 2021-03 is >12mo after 2019-06-30
    assert c["label"] == 0  # never defaults


def test_missing_defaults_sets_na_and_warns() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = assign_labels(_panel(), None, CFG)
    assert out["label"].isna().all()
    assert any("No default labels" in str(w.message) for w in caught)
