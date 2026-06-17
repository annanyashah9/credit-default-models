"""SEC EDGAR financials ingestion.

Fetch the ticker->CIK map and company XBRL "facts" from the SEC EDGAR API
(``data.sec.gov``) and normalize them into a long, point-in-time table. No API key is
required; requests are throttled and carry a descriptive User-Agent with a real contact
email (see :mod:`src.ingest._http`).

Two acquisition paths for facts:
  * **bulk** — download the one-shot ``companyfacts.zip`` (preferred for the full universe);
  * **per-CIK API** — ``/api/xbrl/companyfacts/CIK{cik}.json`` per company, cached on disk
    so re-runs resume (used as a fallback or for incremental updates).

Every normalized row keeps the ``filed`` date so the features stage can select only facts
known as of a given prediction date (no lookahead leakage).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from src.ingest._http import ThrottledSession, build_session

# Columns of the normalized long facts table.
FACT_COLUMNS = [
    "cik",
    "taxonomy",
    "concept",
    "unit",
    "start",
    "end",
    "val",
    "fy",
    "fp",
    "form",
    "filed",
    "frame",
]


def _pad_cik(cik: int | str) -> str:
    """Return a CIK as a 10-digit zero-padded string (EDGAR's canonical form)."""
    return str(int(cik)).zfill(10)


def _raw_edgar_dir(cfg: dict[str, Any]) -> Path:
    """Raw EDGAR cache directory (gitignored), created if missing."""
    path = Path(cfg["paths"]["data_raw"]) / "edgar"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _interim_dir(cfg: dict[str, Any]) -> Path:
    """Interim output directory, created if missing."""
    path = Path(cfg["paths"]["data_interim"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_ticker_cik_map(cfg: dict[str, Any], session: ThrottledSession) -> pd.DataFrame:
    """Fetch and cache the ticker->CIK map from ``company_tickers.json``.

    Args:
        cfg: Project configuration.
        session: Throttled HTTP session for SEC requests.

    Returns:
        DataFrame with columns ``[ticker, cik, title]`` where ``cik`` is the 10-digit
        zero-padded string.
    """
    cache_file = _raw_edgar_dir(cfg) / "company_tickers.json"
    if cache_file.is_file():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        resp = session.get(cfg["edgar"]["company_tickers_url"])
        raw = resp.json()
        cache_file.write_text(json.dumps(raw), encoding="utf-8")

    rows = [
        {"ticker": rec["ticker"], "cik": _pad_cik(rec["cik_str"]), "title": rec["title"]}
        for rec in raw.values()
    ]
    df = pd.DataFrame(rows, columns=["ticker", "cik", "title"])
    df.to_parquet(_interim_dir(cfg) / "cik_map.parquet", index=False)
    return df


def fetch_company_facts(
    cik: int | str, cfg: dict[str, Any], session: ThrottledSession
) -> dict[str, Any] | None:
    """Fetch one company's XBRL facts from the per-CIK API, caching the raw JSON.

    Args:
        cik: Company CIK (any int/str form; zero-padded internally).
        cfg: Project configuration.
        session: Throttled HTTP session for SEC requests.

    Returns:
        The parsed companyfacts JSON, or ``None`` if EDGAR has no facts for this CIK
        (HTTP 404 — common for non-reporting entities).
    """
    cik10 = _pad_cik(cik)
    facts_dir = _raw_edgar_dir(cfg) / "facts"
    facts_dir.mkdir(parents=True, exist_ok=True)
    cache_file = facts_dir / f"CIK{cik10}.json"

    if cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    url = cfg["edgar"]["base_url"] + cfg["edgar"]["companyfacts_path"].format(cik=cik10)
    try:
        resp = session.get(url)
    except Exception as exc:  # noqa: BLE001 - 404 means "no facts", treat as missing
        if "404" in str(exc):
            return None
        raise
    raw = resp.json()
    cache_file.write_text(json.dumps(raw), encoding="utf-8")
    return raw


def normalize_facts(raw: dict[str, Any], concepts: list[str]) -> pd.DataFrame:
    """Flatten a companyfacts JSON into long rows for the allowlisted concepts.

    Args:
        raw: A companyfacts JSON document (as returned by the EDGAR API / bulk zip).
        concepts: XBRL concept names to keep (e.g. ``Assets``, ``Liabilities``).

    Returns:
        DataFrame with :data:`FACT_COLUMNS`. Each row is one reported value with its
        ``filed`` date preserved. Returns an empty (typed) frame if no facts match.
    """
    cik = _pad_cik(raw["cik"]) if "cik" in raw else None
    wanted = set(concepts)
    rows: list[dict[str, Any]] = []

    for taxonomy, tax_concepts in raw.get("facts", {}).items():
        for concept, payload in tax_concepts.items():
            if concept not in wanted:
                continue
            for unit, entries in payload.get("units", {}).items():
                for e in entries:
                    rows.append(
                        {
                            "cik": cik,
                            "taxonomy": taxonomy,
                            "concept": concept,
                            "unit": unit,
                            "start": e.get("start"),
                            "end": e.get("end"),
                            "val": e.get("val"),
                            "fy": e.get("fy"),
                            "fp": e.get("fp"),
                            "form": e.get("form"),
                            "filed": e.get("filed"),
                            "frame": e.get("frame"),
                        }
                    )

    return pd.DataFrame(rows, columns=FACT_COLUMNS)


def download_bulk_companyfacts(cfg: dict[str, Any], session: ThrottledSession) -> Path | None:
    """Download the bulk ``companyfacts.zip`` to the raw cache, if reachable.

    Returns the local zip path, or ``None`` if the bulk URL is unavailable (caller
    should fall back to the per-CIK API).
    """
    url = cfg["edgar"].get("bulk_companyfacts_url")
    if not url:
        return None
    dest = _raw_edgar_dir(cfg) / "companyfacts.zip"
    if dest.is_file():
        return dest
    try:
        resp = session.get(url, stream=True)
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):  # 1 MiB chunks
                fh.write(chunk)
    except Exception:  # noqa: BLE001 - any failure means "use the API fallback"
        if dest.is_file():
            dest.unlink()
        return None
    return dest


def _iter_bulk_members(zip_path: Path) -> Iterator[dict[str, Any]]:
    """Yield each companyfacts JSON document from the bulk zip, one member at a time."""
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.endswith(".json"):
                continue
            with zf.open(name) as fh:
                yield json.loads(fh.read())


def ingest_edgar(cfg: dict[str, Any], session: ThrottledSession | None = None) -> Path:
    """Run the EDGAR ingest: build the CIK map and the long facts table.

    Prefers the bulk zip when ``edgar.use_bulk`` is set and the download succeeds;
    otherwise fetches per-CIK over the universe (all mapped CIKs, or ``universe.tickers``
    when that list is non-empty). Writes ``data/interim/edgar_facts.parquet``.

    Args:
        cfg: Project configuration.
        session: Optional pre-built session (mainly for testing); built from ``cfg`` if omitted.

    Returns:
        Path to the written ``edgar_facts.parquet``.
    """
    owns_session = session is None
    session = session or build_session(cfg)
    try:
        cik_map = load_ticker_cik_map(cfg, session)
        concepts = list(cfg["edgar"]["concepts"])

        tickers = cfg.get("universe", {}).get("tickers") or []
        if tickers:
            subset = cik_map[cik_map["ticker"].isin(tickers)]
            wanted_ciks: set[str] | None = set(subset["cik"])
        else:
            wanted_ciks = None  # full universe

        frames: list[pd.DataFrame] = []

        zip_path = download_bulk_companyfacts(cfg, session) if cfg["edgar"].get("use_bulk") else None
        if zip_path is not None:
            for raw in _iter_bulk_members(zip_path):
                if wanted_ciks is not None and _pad_cik(raw.get("cik", 0)) not in wanted_ciks:
                    continue
                frames.append(normalize_facts(raw, concepts))
        else:
            ciks = sorted(wanted_ciks) if wanted_ciks is not None else list(cik_map["cik"])
            for cik in ciks:
                raw = fetch_company_facts(cik, cfg, session)
                if raw is not None:
                    frames.append(normalize_facts(raw, concepts))

        facts = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(columns=FACT_COLUMNS)
        )
        out_path = _interim_dir(cfg) / "edgar_facts.parquet"
        facts.to_parquet(out_path, index=False)
        return out_path
    finally:
        if owns_session:
            session.close()


if __name__ == "__main__":
    from src.config import load_config

    out = ingest_edgar(load_config())
    print(f"Wrote EDGAR facts to {out}")
