"""Point-in-time panel construction and feature engineering.

Turn the ingest artifacts (`cik_map`, `edgar_facts`, `prices`, `defaults`) into one
modeling panel of (firm, observation-date) rows. Observations are annual, anchored on a
fixed calendar grid; every feature uses only data with ``filed <= obs_date`` so there is
no lookahead leakage. The panel carries the 12-month default label plus accounting ratios,
market variables, and the raw inputs the Merton model needs (distance-to-default itself is
computed later in the models stage).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Revenue is reported under several XBRL tags across firms/years (ASC 606 changed the tag);
# we extract all variants and coalesce them into one revenue series, in priority order.
REVENUE_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
]

# EDGAR concepts (from the ingest allowlist) classified by reporting type. Balance-sheet
# items are instantaneous (stocks); income-statement items are durations (flows).
_STOCK_CONCEPTS = [
    "Assets",
    "Liabilities",
    "LiabilitiesCurrent",
    "CommonStockSharesOutstanding",
    "RetainedEarningsAccumulatedDeficit",  # balance-sheet instant, not a flow
]
_FLOW_CONCEPTS = [
    "NetIncomeLoss",
    "OperatingIncomeLoss",
    *REVENUE_TAGS,
]

# Final column order of the feature panel.
PANEL_COLUMNS = [
    "cik",
    "ticker",
    "obs_date",
    "horizon_end",
    "label",
    "roa",
    "leverage",
    "re_ta",
    "ebit_ta",
    "sales_ta",
    "curr_liab_ta",
    "log_assets",
    "last_close",
    "equity_vol",
    "trailing_return",
    "equity_value",
    "debt_face",
    "risk_free",
    "horizon_years",
]

_RATIO_COLUMNS = ["roa", "leverage", "re_ta", "ebit_ta", "sales_ta", "curr_liab_ta", "log_assets"]


def _interim_dir(cfg: dict[str, Any]) -> Path:
    """Interim output directory, created if missing."""
    path = Path(cfg["paths"]["data_interim"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    """Element-wise division that yields NaN when the denominator is zero or missing."""
    den = den.where(den != 0)
    return num / den


def observation_dates(cfg: dict[str, Any]) -> list[pd.Timestamp]:
    """Annual observation grid, leakage-safe within the label coverage window.

    Returns one date per year at ``features.obs_month_day``, from ``features.start_year``
    up to the latest year whose 12-month forward window still ends on or before
    ``split.label_coverage_end``.
    """
    month, day = (int(x) for x in cfg["features"]["obs_month_day"].split("-"))
    start_year = int(cfg["features"]["start_year"])
    coverage_end = pd.Timestamp(cfg["split"]["label_coverage_end"])
    horizon = int(cfg["horizon"]["default_months"])

    dates: list[pd.Timestamp] = []
    for year in range(start_year, coverage_end.year + 1):
        d = pd.Timestamp(year=year, month=month, day=day)
        if d + pd.DateOffset(months=horizon) <= coverage_end:
            dates.append(d)
    return dates


def point_in_time_financials(
    facts: pd.DataFrame, obs_dates: list[pd.Timestamp], cfg: dict[str, Any]
) -> pd.DataFrame:
    """Select each firm's latest financials known as of each observation date.

    For every (cik, obs_date): keep facts with ``filed <= obs_date``; for each concept take
    the most recent period (``end``), tie-broken by latest ``filed``. Balance-sheet stocks
    take the latest instant; income flows are restricted to ~annual periods
    (``end - start >= features.min_annual_period_days``) so quarterly figures are not mixed in.

    Returns:
        Wide DataFrame with one row per (cik, obs_date) and one column per concept present.
    """
    if facts.empty:
        return pd.DataFrame(columns=["cik", "obs_date", *_STOCK_CONCEPTS, *_FLOW_CONCEPTS])

    f = facts.copy()
    f["filed"] = pd.to_datetime(f["filed"], errors="coerce")
    f["end"] = pd.to_datetime(f["end"], errors="coerce")
    f["start"] = pd.to_datetime(f["start"], errors="coerce")
    f["val"] = pd.to_numeric(f["val"], errors="coerce")
    f = f.dropna(subset=["filed", "end", "val"])

    min_days = int(cfg["features"]["min_annual_period_days"])
    is_stock = f["concept"].isin(_STOCK_CONCEPTS)
    period_days = (f["end"] - f["start"]).dt.days
    is_annual_flow = f["concept"].isin(_FLOW_CONCEPTS) & (period_days >= min_days)
    kept = f[is_stock | is_annual_flow]

    rows: list[pd.DataFrame] = []
    for obs_date in obs_dates:
        avail = kept[kept["filed"] <= obs_date]
        if avail.empty:
            continue
        # The desired fact per (cik, concept) is the latest period, then latest filing.
        picked = (
            avail.sort_values(["cik", "concept", "end", "filed"])
            .groupby(["cik", "concept"], as_index=False)
            .last()
        )
        wide = picked.pivot(index="cik", columns="concept", values="val").reset_index()
        wide["obs_date"] = obs_date
        rows.append(wide)

    if not rows:
        return pd.DataFrame(columns=["cik", "obs_date", *_STOCK_CONCEPTS, *_FLOW_CONCEPTS])

    out = pd.concat(rows, ignore_index=True)
    for concept in _STOCK_CONCEPTS + _FLOW_CONCEPTS:
        if concept not in out.columns:
            out[concept] = np.nan
    return out


def _coalesce_revenue(df: pd.DataFrame) -> pd.Series:
    """Coalesce the revenue tag variants into one series, in REVENUE_TAGS priority order."""
    revenue = pd.Series(np.nan, index=df.index)
    for tag in REVENUE_TAGS:
        if tag in df.columns:
            revenue = revenue.combine_first(df[tag])
    return revenue


def compute_ratios(fin_wide: pd.DataFrame) -> pd.DataFrame:
    """Compute Altman-style accounting ratios from the point-in-time financials."""
    df = fin_wide
    assets = df.get("Assets")
    out = pd.DataFrame({"cik": df["cik"], "obs_date": df["obs_date"]})
    out["roa"] = _safe_div(df.get("NetIncomeLoss"), assets)
    out["leverage"] = _safe_div(df.get("Liabilities"), assets)
    out["re_ta"] = _safe_div(df.get("RetainedEarningsAccumulatedDeficit"), assets)
    out["ebit_ta"] = _safe_div(df.get("OperatingIncomeLoss"), assets)
    out["sales_ta"] = _safe_div(_coalesce_revenue(df), assets)
    out["curr_liab_ta"] = _safe_div(df.get("LiabilitiesCurrent"), assets)
    out["log_assets"] = np.log(assets.where(assets > 0)) if assets is not None else np.nan
    return out


def _equity_vol(adj_close: pd.Series, window: int) -> float:
    """Annualized volatility of daily log returns over the trailing ``window`` days."""
    series = adj_close.dropna().tail(window + 1)
    if len(series) < 2:
        return np.nan
    log_ret = np.log(series / series.shift(1)).dropna()
    if log_ret.empty:
        return np.nan
    return float(log_ret.std(ddof=1) * np.sqrt(252))


def _trailing_return(adj_close: pd.Series, window: int) -> float:
    """Simple return over the trailing ``window`` days (last vs window-days-prior)."""
    series = adj_close.dropna()
    if len(series) < 2:
        return np.nan
    last = series.iloc[-1]
    prior = series.iloc[-min(window + 1, len(series))]
    if prior == 0:
        return np.nan
    return float(last / prior - 1.0)


def market_features(
    prices: pd.DataFrame, obs_dates: list[pd.Timestamp], cfg: dict[str, Any]
) -> pd.DataFrame:
    """Compute market variables per (cik, obs_date) from prices known as of each date."""
    cols = ["cik", "obs_date", "last_close", "equity_vol", "trailing_return"]
    if prices.empty:
        return pd.DataFrame(columns=cols)

    p = prices.copy()
    p["date"] = pd.to_datetime(p["date"], errors="coerce")
    # Prefer adjusted close; fall back to raw close where adjusted is missing.
    p["px"] = pd.to_numeric(p.get("adj_close"), errors="coerce")
    p["px"] = p["px"].fillna(pd.to_numeric(p.get("close"), errors="coerce"))
    p = p.dropna(subset=["date"]).sort_values(["cik", "date"])

    vol_window = int(cfg["features"]["vol_window_days"])
    ret_window = int(cfg["features"]["return_window_days"])

    rows: list[dict[str, Any]] = []
    for obs_date in obs_dates:
        avail = p[p["date"] <= obs_date]
        for cik, grp in avail.groupby("cik"):
            px = grp["px"]
            if px.dropna().empty:
                continue
            rows.append(
                {
                    "cik": cik,
                    "obs_date": obs_date,
                    "last_close": float(px.dropna().iloc[-1]),
                    "equity_vol": _equity_vol(px, vol_window),
                    "trailing_return": _trailing_return(px, ret_window),
                }
            )
    return pd.DataFrame(rows, columns=cols)


def merton_inputs(
    fin_wide: pd.DataFrame, market: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Assemble the raw inputs the Merton model needs (not the DtD itself).

    ``debt_face`` uses the KMV default barrier: current liabilities plus half of
    non-current liabilities. ``equity_value`` is last close times shares outstanding.
    """
    fin = fin_wide.copy()
    curr = fin.get("LiabilitiesCurrent")
    total = fin.get("Liabilities")
    noncurrent = (total - curr) if (curr is not None and total is not None) else np.nan
    fin["debt_face"] = curr + 0.5 * noncurrent if curr is not None else np.nan

    merged = fin[["cik", "obs_date", "debt_face", "CommonStockSharesOutstanding"]].merge(
        market[["cik", "obs_date", "last_close", "equity_vol"]],
        on=["cik", "obs_date"],
        how="left",
    )
    merged["equity_value"] = merged["last_close"] * merged["CommonStockSharesOutstanding"]
    merged["risk_free"] = float(cfg["models"]["merton"]["risk_free_rate"])
    merged["horizon_years"] = int(cfg["horizon"]["default_months"]) / 12.0
    return merged[
        ["cik", "obs_date", "debt_face", "equity_value", "equity_vol", "risk_free", "horizon_years"]
    ]


def assign_labels(
    panel: pd.DataFrame, defaults: pd.DataFrame | None, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Attach the 12-month default label and drop post-default observations.

    ``label`` is 1 when a default falls in ``(obs_date, horizon_end]``, else 0. Rows whose
    firm has already defaulted on or before ``obs_date`` are dropped (the firm exits the
    panel). If no defaults are available, ``label`` is set to ``NA`` and a warning is issued.
    """
    horizon = int(cfg["horizon"]["default_months"])
    out = panel.copy()
    out["horizon_end"] = out["obs_date"] + pd.DateOffset(months=horizon)

    if defaults is None or defaults.empty:
        warnings.warn(
            "No default labels available (defaults.parquet missing/empty); "
            "label set to NA. Provide the LoPucki Cases file to populate labels.",
            stacklevel=2,
        )
        out["label"] = pd.NA
        return out

    d = defaults.copy()
    d["default_date"] = pd.to_datetime(d["default_date"], errors="coerce")
    first_default = d.dropna(subset=["default_date"]).groupby("cik")["default_date"].min()

    dd = out["cik"].map(first_default)
    # Drop rows where the firm already defaulted at/before the observation date.
    out = out[dd.isna() | (dd > out["obs_date"])].copy()
    dd = out["cik"].map(first_default)
    out["label"] = ((dd > out["obs_date"]) & (dd <= out["horizon_end"])).astype("Int64")
    return out


def _winsorize(df: pd.DataFrame, columns: list[str], quantiles: list[float]) -> pd.DataFrame:
    """Clip the given columns to their [lo, hi] quantiles (computed per column)."""
    lo, hi = quantiles
    out = df.copy()
    for col in columns:
        if col in out.columns and out[col].notna().any():
            low, high = out[col].quantile(lo), out[col].quantile(hi)
            out[col] = out[col].clip(low, high)
    return out


def build_panel(cfg: dict[str, Any]) -> Path:
    """Build the full feature panel and write ``data/interim/feature_panel.parquet``.

    Loads the ingest artifacts, assembles point-in-time financials, ratios, market
    variables, and Merton inputs per (cik, obs_date), winsorizes the ratios, attaches the
    default label, and writes the panel.

    Returns:
        Path to the written ``feature_panel.parquet``.
    """
    interim = _interim_dir(cfg)
    facts = pd.read_parquet(interim / "edgar_facts.parquet")
    cik_map = pd.read_parquet(interim / "cik_map.parquet")
    prices_path = interim / "prices.parquet"
    prices = pd.read_parquet(prices_path) if prices_path.is_file() else pd.DataFrame()
    defaults_path = interim / "defaults.parquet"
    defaults = pd.read_parquet(defaults_path) if defaults_path.is_file() else None

    obs_dates = observation_dates(cfg)
    fin = point_in_time_financials(facts, obs_dates, cfg)
    ratios = compute_ratios(fin)
    market = market_features(prices, obs_dates, cfg)
    merton = merton_inputs(fin, market, cfg)

    # equity_vol is a market feature; merton_inputs also carries it for the models stage,
    # so take it from market here and exclude it from the merton merge to avoid a collision.
    merton_cols = ["cik", "obs_date", "debt_face", "equity_value", "risk_free", "horizon_years"]
    panel = ratios.merge(
        market[["cik", "obs_date", "last_close", "equity_vol", "trailing_return"]],
        on=["cik", "obs_date"],
        how="left",
    ).merge(merton[merton_cols], on=["cik", "obs_date"], how="left")

    ticker_by_cik = dict(zip(cik_map["cik"], cik_map["ticker"]))
    panel["ticker"] = panel["cik"].map(ticker_by_cik)

    panel = _winsorize(panel, _RATIO_COLUMNS, list(cfg["features"]["winsorize_quantiles"]))
    panel = assign_labels(panel, defaults, cfg)

    panel = panel.reindex(columns=PANEL_COLUMNS)
    out_path = interim / "feature_panel.parquet"
    panel.to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    from src.config import load_config

    out = build_panel(load_config())
    print(f"Wrote feature panel to {out}")
