"""Tests for LoPucki default-label construction (offline, synthetic frames).

Cases link to EDGAR by the pre-bankruptcy CIK (``CikBefore``), so the synthetic frames use
the canonical ``cik`` column (raw, float-typed as in the real BRD export).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ingest.labels import LABEL_COLUMNS, build_default_labels

CFG = {
    "lopucki": {"min_chapter": [7, 11], "link_on": "cik_before"},
    "split": {"label_coverage_end": "2022-12-31"},
}


def _cases() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["Alpha", "Beta", "Gamma", "Delta", "AlphaRefile"],
            # Float CIKs as in the real export; Gamma's CIK is missing.
            "cik": [1001.0, 2002.0, np.nan, 4004.0, 1001.0],
            "date_filed": [
                "5/1/2010",    # Alpha: ch 11, in range, CIK 1001 -> kept
                "6/15/2015",   # Beta: ch 7, in range -> kept
                "1/1/2008",    # Gamma: missing CIK -> dropped
                "3/3/2012",    # Delta: chapter "no order for relief" -> dropped
                "9/9/2018",    # AlphaRefile: same CIK 1001 (Chapter 22) -> second row kept
            ],
            "chapter": ["11", "7", "11", "no order for relief", "11"],
        }
    )


def test_columns() -> None:
    out = build_default_labels(_cases(), CFG)
    assert list(out.columns) == LABEL_COLUMNS


def test_links_by_cik_and_zero_pads() -> None:
    out = build_default_labels(_cases(), CFG)
    # Alpha (1001), Beta (2002), and the AlphaRefile (1001 again) survive.
    assert set(out["cik"]) == {"0000001001", "0000002002"}
    assert (out["cik"].str.len() == 10).all()


def test_chapter_22_yields_two_rows_for_one_cik() -> None:
    out = build_default_labels(_cases(), CFG)
    assert (out["cik"] == "0000001001").sum() == 2


def test_drops_missing_cik_and_nonnumeric_chapter() -> None:
    out = build_default_labels(_cases(), CFG)
    # 6 input cases -> Gamma/Epsilon (missing CIK) and Delta (bad chapter) dropped = 3 kept.
    assert len(out) == 3


def test_types_and_coverage_clip() -> None:
    out = build_default_labels(_cases(), CFG)
    assert out["chapter"].dtype == int
    assert pd.api.types.is_datetime64_any_dtype(out["default_date"])
    assert (out["source"] == "lopucki").all()
    assert (out["default_date"] <= pd.Timestamp("2022-12-31")).all()
