"""Top-level pipeline runner: ingest -> features -> models -> evaluation.

Assembles a bounded, free-data universe (all XBRL-era defaulters by CIK + a control sample of
survivors), then runs every stage end to end:

    EDGAR facts + prices + LoPucki labels  ->  point-in-time feature panel  ->
    Merton / hazard / LightGBM scores  ->  shared out-of-time metrics + plots.

Delisted defaulters contribute financials and labels but no prices (free sources purge them),
so the accounting-based models cover the full sample while Merton / the ML full view cover only
the price-covered subset — exactly as documented in the README.

Run: ``python run_pipeline.py`` (reads config.yaml; writes to data/interim and artifacts/reports).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.evaluation import metrics
from src.features import build_features as bf
from src.ingest import edgar, labels as labelmod, prices as pricemod
from src.ingest._http import ThrottledSession, build_session
from src.models import hazard, merton, ml


def _interim(cfg: dict[str, Any]) -> Path:
    path = Path(cfg["paths"]["data_interim"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def assemble_and_ingest(cfg: dict[str, Any], session: ThrottledSession) -> tuple[int, int]:
    """Build the universe and write the four interim ingest artifacts.

    Returns ``(n_firms_with_facts, n_firms_with_prices)``.
    """
    interim = _interim(cfg)
    concepts = cfg["edgar"]["concepts"]

    print("[ingest] ticker->CIK map + LoPucki labels ...")
    cik_map = edgar.load_ticker_cik_map(cfg, session)        # writes cik_map.parquet
    labelmod.ingest_labels(cfg, cik_map=cik_map)             # writes defaults.parquet
    defaults = pd.read_parquet(interim / "defaults.parquet")
    defaults["year"] = pd.to_datetime(defaults["default_date"]).dt.year

    min_year = int(cfg["run"]["defaulter_min_year"])
    n_surv = int(cfg["run"]["n_survivors"])
    seed = int(cfg.get("seed", 42))

    def_ciks = sorted(defaults[defaults["year"] >= min_year]["cik"].unique())
    rng = np.random.default_rng(seed)
    surv_pool = (
        cik_map[~cik_map["cik"].isin(set(defaults["cik"]))]["cik"].drop_duplicates().tolist()
    )
    rng.shuffle(surv_pool)
    universe = list(dict.fromkeys(def_ciks + surv_pool[:n_surv]))
    print(f"[ingest] universe: {len(def_ciks)} defaulters + {n_surv} survivors = {len(universe)} CIKs")

    print("[ingest] fetching companyfacts (cached/resumable) ...")
    frames, kept = [], []
    for i, cik in enumerate(universe, 1):
        try:
            raw = edgar.fetch_company_facts(cik, cfg, session)
        except Exception:  # noqa: BLE001 - skip transient failures, keep the run going
            continue
        if raw is None:
            continue
        f = edgar.normalize_facts(raw, concepts)
        if f.empty:
            continue
        frames.append(f)
        kept.append(cik)
        if i % 100 == 0:
            print(f"[ingest]   facts {i}/{len(universe)} ...")
    pd.concat(frames, ignore_index=True).to_parquet(interim / "edgar_facts.parquet", index=False)

    print("[ingest] fetching prices for firms with a current ticker ...")
    tmap = cik_map[cik_map["cik"].isin(kept)]
    start, end = cfg["prices"]["start_date"], cfg["prices"]["end_date"]
    pxf = []
    for j, (_, r) in enumerate(tmap.iterrows(), 1):
        try:
            df = pricemod.fetch_prices(r["ticker"], start, end, cfg)
        except Exception:  # noqa: BLE001
            continue
        if df.empty:
            continue
        df = df.copy()
        df.insert(0, "ticker", r["ticker"])
        df.insert(0, "cik", r["cik"])
        pxf.append(df)
        if j % 100 == 0:
            print(f"[ingest]   prices {j}/{len(tmap)} ...")
    if pxf:
        pd.concat(pxf, ignore_index=True).to_parquet(interim / "prices.parquet", index=False)

    return len(kept), len(pxf)


def main() -> None:
    warnings.simplefilter("ignore")
    cfg = load_config()
    interim = _interim(cfg)

    session = build_session(cfg)
    try:
        n_firms, n_priced = assemble_and_ingest(cfg, session)
    finally:
        session.close()
    print(f"[ingest] done: {n_firms} firms with facts, {n_priced} with prices\n")

    print("[features] building point-in-time panel ...")
    bf.build_panel(cfg)
    panel = pd.read_parquet(interim / "feature_panel.parquet")
    print(f"[features] panel rows={len(panel)}, labeled={int(panel['label'].notna().sum())}, "
          f"positives={int(panel['label'].fillna(0).sum())}\n")

    print("[models] Merton ...")
    merton.compute_merton(panel, cfg).to_parquet(interim / "merton_scores.parquet", index=False)
    print("[models] hazard ...")
    hazard.run_hazard(cfg)
    print("[models] LightGBM (two views) ...")
    ml.run_ml(cfg)
    print()

    print("[evaluation] comparing models out-of-time ...\n")
    tables = metrics.compare_models(cfg)

    hz = pd.read_parquet(interim / "hazard_scores.parquet")
    mls = pd.read_parquet(interim / "ml_scores.parquet")
    hzt = hz[hz["split"] == "test"]
    mlt = mls[(mls["view"] == "accounting") & (mls["split"] == "test")]
    metrics.plot_reports(
        tables,
        {"hazard": (hzt["label"], hzt["hazard_pd"]),
         "ml_accounting": (mlt["label"], mlt["ml_pd"])},
        cfg,
    )
    print(f"\n[done] results (CSVs + PNGs) in {cfg['paths']['reports']}")


if __name__ == "__main__":
    main()
