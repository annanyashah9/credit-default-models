"""Equity price ingestion.

Fetch daily OHLCV prices via yfinance, with Stooq (``pandas_datareader``) as an automatic
fallback when yfinance returns nothing. Prices are cached per ticker under the raw cache so
re-runs resume. Downstream, the features stage derives equity value and equity volatility
from these series; ingest only fetches and caches the raw bars.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

# Canonical output columns for a single ticker's price history.
PRICE_COLUMNS = ["date", "open", "high", "low", "close", "adj_close", "volume"]


def _raw_prices_dir(cfg: dict[str, Any]) -> Path:
    """Raw price cache directory (gitignored), created if missing."""
    path = Path(cfg["paths"]["data_raw"]) / "prices"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _interim_dir(cfg: dict[str, Any]) -> Path:
    """Interim output directory, created if missing."""
    path = Path(cfg["paths"]["data_interim"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _empty_prices() -> pd.DataFrame:
    """An empty, correctly-typed price frame."""
    return pd.DataFrame(columns=PRICE_COLUMNS)


def _fetch_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch daily bars from yfinance, normalized to :data:`PRICE_COLUMNS`."""
    import yfinance as yf

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        return _empty_prices()

    # yfinance may return MultiIndex columns when given a single ticker; flatten them.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw.reset_index().rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    for col in PRICE_COLUMNS:
        if col not in raw.columns:
            raw[col] = pd.NA
    return raw[PRICE_COLUMNS]


def _fetch_stooq(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch daily bars from Stooq via pandas-datareader (fallback source).

    Stooq has no adjusted-close column, so ``adj_close`` is filled from ``close``.
    """
    from pandas_datareader import data as pdr

    raw = pdr.DataReader(ticker, "stooq", start=start, end=end)
    if raw is None or raw.empty:
        return _empty_prices()

    raw = raw.sort_index().reset_index().rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    raw["adj_close"] = raw["close"]
    return raw[PRICE_COLUMNS]


def fetch_prices(ticker: str, start: str, end: str, cfg: dict[str, Any]) -> pd.DataFrame:
    """Fetch one ticker's price history, yfinance first then Stooq, with caching.

    Args:
        ticker: Equity ticker symbol.
        start: Inclusive start date (``YYYY-MM-DD``).
        end: Exclusive/inclusive end date per provider (``YYYY-MM-DD``).
        cfg: Project configuration.

    Returns:
        DataFrame with :data:`PRICE_COLUMNS`; empty if neither source has data.
    """
    # Cache key includes the requested range so a narrow earlier fetch never shadows a
    # wider later one (different ranges -> different files).
    cache_file = _raw_prices_dir(cfg) / f"{ticker}_{start}_{end}.parquet"
    if cache_file.is_file():
        return pd.read_parquet(cache_file)

    try:
        df = _fetch_yfinance(ticker, start, end)
    except Exception:  # noqa: BLE001 - fall back to Stooq on any yfinance failure
        df = _empty_prices()

    if df.empty:
        try:
            df = _fetch_stooq(ticker, start, end)
        except Exception:  # noqa: BLE001 - both sources failed; return empty
            df = _empty_prices()

    if not df.empty:
        df.to_parquet(cache_file, index=False)
    return df


def ingest_prices(cfg: dict[str, Any], cik_map: pd.DataFrame | None = None) -> Path:
    """Fetch prices for the universe and write ``data/interim/prices.parquet``.

    The universe is ``universe.tickers`` when non-empty, otherwise every ticker in the
    CIK map. Each ticker's bars are tagged with its CIK so the features stage can join
    prices to financials.

    Args:
        cfg: Project configuration.
        cik_map: Optional ticker->CIK map (columns ``ticker``, ``cik``). Loaded from
            ``data/interim/cik_map.parquet`` if omitted.

    Returns:
        Path to the written ``prices.parquet``.
    """
    if cik_map is None:
        cik_map = pd.read_parquet(_interim_dir(cfg) / "cik_map.parquet")

    tickers = cfg.get("universe", {}).get("tickers") or list(cik_map["ticker"])
    ticker_to_cik = dict(zip(cik_map["ticker"], cik_map["cik"]))

    start = cfg["prices"]["start_date"]
    end = cfg["prices"]["end_date"]

    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        df = fetch_prices(ticker, start, end, cfg)
        if df.empty:
            continue
        df = df.copy()
        df.insert(0, "ticker", ticker)
        df.insert(0, "cik", ticker_to_cik.get(ticker))
        frames.append(df)

    prices = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["cik", "ticker", *PRICE_COLUMNS])
    )
    out_path = _interim_dir(cfg) / "prices.parquet"
    prices.to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    from src.config import load_config

    out = ingest_prices(load_config())
    print(f"Wrote prices to {out}")
