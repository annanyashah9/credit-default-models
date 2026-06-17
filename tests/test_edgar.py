"""Tests for EDGAR fact normalization (offline, fixture-based)."""

from __future__ import annotations

import json
from pathlib import Path

from src.ingest.edgar import FACT_COLUMNS, _pad_cik, normalize_facts

FIXTURE = Path(__file__).parent / "fixtures" / "sample_companyfacts.json"

CONCEPTS = [
    "Assets",
    "Liabilities",
    "LiabilitiesCurrent",
    "NetIncomeLoss",
    "Revenues",
    "RetainedEarningsAccumulatedDeficit",
    "OperatingIncomeLoss",
    "CommonStockSharesOutstanding",
]


def _load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_pad_cik_zero_pads_to_ten_digits() -> None:
    assert _pad_cik(320193) == "0000320193"
    assert _pad_cik("320193") == "0000320193"


def test_normalize_returns_expected_columns() -> None:
    df = normalize_facts(_load_fixture(), CONCEPTS)
    assert list(df.columns) == FACT_COLUMNS


def test_normalize_keeps_only_allowlisted_concepts() -> None:
    df = normalize_facts(_load_fixture(), CONCEPTS)
    # The fixture contains Assets (2 rows), Liabilities (1 row), and a non-allowlisted
    # GoodwillImpairmentLoss concept that must be dropped.
    assert set(df["concept"]) == {"Assets", "Liabilities"}
    assert len(df) == 3


def test_normalize_preserves_filed_and_cik() -> None:
    df = normalize_facts(_load_fixture(), CONCEPTS)
    assert df["filed"].notna().all()
    assert (df["cik"] == "0000320193").all()


def test_normalize_empty_when_no_concepts_match() -> None:
    df = normalize_facts(_load_fixture(), ["SomethingElse"])
    assert df.empty
    assert list(df.columns) == FACT_COLUMNS
