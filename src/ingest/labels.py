"""Default-label ingestion from the LoPucki Bankruptcy Research Database (BRD).

The LoPucki BRD has no API: the Cases table is a file the user downloads and places at
``lopucki.cases_path``. The table carries the pre-bankruptcy filer's SEC CIK in
``CikBefore``, so cases link to our EDGAR universe **directly by CIK** (exact, no fuzzy
ticker matching). This module reads the file, keeps the filings that count as default
(chapters in ``lopucki.min_chapter``), parses and clips filing dates to the label coverage
window, and writes the default labels used as the target across all three models.

:func:`load_lopucki_cases` fails with a clear message if the file is missing, while
:func:`build_default_labels` works on any in-memory frame with the canonical columns (so it
is unit-testable without the file).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

# Canonical column names this module works in, mapped from LoPucki BRD headers.
# Several candidates are accepted because BRD exports have varied over time. The CIK is the
# pre-bankruptcy filer (CikBefore) — the entity whose EDGAR filings feed our features.
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "name": ("NameCorp", "Name", "DebtorName"),
    "cik": ("CikBefore", "Cik"),
    "date_filed": ("DateFiled", "FilingDate", "DateFiled1"),
    "chapter": ("Chapter", "ChapterFiled"),
}

CANONICAL_COLUMNS = list(_COLUMN_ALIASES.keys())
LABEL_COLUMNS = ["cik", "default_date", "chapter", "source"]


def _interim_dir(cfg: dict[str, Any]) -> Path:
    """Interim output directory, created if missing."""
    path = Path(cfg["paths"]["data_interim"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _pad_cik(value: Any) -> str | None:
    """Return a CIK as a 10-digit zero-padded string, or ``None`` if blank/non-numeric.

    Handles the BRD's float-typed CIKs (e.g. ``1097081.0``) and missing values (``NaN``).
    """
    num = pd.to_numeric(value, errors="coerce")
    if pd.isna(num):
        return None
    return str(int(num)).zfill(10)


def _rename_to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Rename recognized LoPucki columns to canonical names; keep already-canonical ones.

    Raises:
        KeyError: If a required canonical column cannot be resolved from the headers.
    """
    lower = {c.lower(): c for c in df.columns}
    rename: dict[str, str] = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        match = next((lower[a.lower()] for a in aliases if a.lower() in lower), None)
        if match is None:
            raise KeyError(
                f"LoPucki cases file is missing a column for '{canonical}' "
                f"(looked for {aliases!r})"
            )
        rename[match] = canonical
    return df.rename(columns=rename)


def load_lopucki_cases(cfg: dict[str, Any]) -> pd.DataFrame:
    """Read the LoPucki BRD Cases table from ``lopucki.cases_path``.

    Args:
        cfg: Project configuration.

    Returns:
        DataFrame with the canonical columns :data:`CANONICAL_COLUMNS`.

    Raises:
        FileNotFoundError: If the configured cases file does not exist (it must be
            downloaded from the LoPucki BRD and placed at ``lopucki.cases_path``).
    """
    path = Path(cfg["lopucki"]["cases_path"])
    if not path.is_file():
        raise FileNotFoundError(
            f"LoPucki Cases table not found at {path}. Download the BRD Cases table and "
            "place it at the path configured under lopucki.cases_path."
        )

    if path.suffix.lower() in {".xls", ".xlsx"}:
        cases = pd.read_excel(path)
    else:
        # BRD CSV exports are Windows-encoded, not UTF-8 (accented company names).
        try:
            cases = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            cases = pd.read_csv(path, encoding="latin-1")

    cases = _rename_to_canonical(cases)
    return cases[CANONICAL_COLUMNS]


def build_default_labels(cases: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Turn LoPucki cases into CIK-linked default labels.

    Keeps cases whose chapter is in ``lopucki.min_chapter``, links by the pre-bankruptcy
    CIK (``CikBefore``, zero-padded), parses the filing date, and clips to
    ``split.label_coverage_end``. Cases with a missing/non-numeric CIK or a non-numeric
    chapter (e.g. "no order for relief") are dropped.

    Args:
        cases: Cases frame with canonical columns :data:`CANONICAL_COLUMNS`.
        cfg: Project configuration.

    Returns:
        DataFrame with :data:`LABEL_COLUMNS`: ``cik``, ``default_date`` (Timestamp),
        ``chapter`` (int), ``source``. One row per linked default; Chapter-22 refilings can
        legitimately produce more than one row per CIK.
    """
    df = cases.copy()
    df["cik"] = df["cik"].map(_pad_cik)
    df["default_date"] = pd.to_datetime(df["date_filed"], errors="coerce")
    df["chapter"] = pd.to_numeric(df["chapter"], errors="coerce").astype("Int64")

    keep_chapters = set(cfg["lopucki"]["min_chapter"])
    coverage_end = pd.Timestamp(cfg["split"]["label_coverage_end"])

    df = df[
        df["cik"].notna()
        & df["chapter"].isin(keep_chapters)
        & df["default_date"].notna()
        & (df["default_date"] <= coverage_end)
    ]

    df["source"] = "lopucki"
    out = df[["cik", "default_date", "chapter", "source"]].copy()
    out["chapter"] = out["chapter"].astype(int)
    return out.reset_index(drop=True)


def ingest_labels(cfg: dict[str, Any], cik_map: pd.DataFrame | None = None) -> Path:
    """Run the labels ingest and write ``data/interim/defaults.parquet``.

    Links cases directly by CIK. ``cik_map`` is used only to log a coverage report (how
    many default CIKs are present in our EDGAR universe) as a sanity signal.

    Args:
        cfg: Project configuration.
        cik_map: Optional ticker->CIK map; loaded from ``data/interim/cik_map.parquet`` if
            omitted and present (purely for the coverage report).

    Returns:
        Path to the written ``defaults.parquet``.
    """
    cases = load_lopucki_cases(cfg)
    labels = build_default_labels(cases, cfg)

    if cik_map is None:
        cik_map_path = _interim_dir(cfg) / "cik_map.parquet"
        cik_map = pd.read_parquet(cik_map_path) if cik_map_path.is_file() else None

    n_cases = len(cases)
    n_default_ciks = labels["cik"].nunique()
    print(
        f"LoPucki labels: {n_cases} cases read -> {len(labels)} default rows "
        f"across {n_default_ciks} distinct CIKs (chapters {cfg['lopucki']['min_chapter']}, "
        f"through {cfg['split']['label_coverage_end']})."
    )
    if cik_map is not None:
        in_universe = labels["cik"].isin(set(cik_map["cik"])).sum()
        print(
            f"  coverage: {in_universe}/{len(labels)} default rows link to a CIK in the "
            f"EDGAR universe ({cik_map['cik'].nunique()} firms)."
        )

    out_path = _interim_dir(cfg) / "defaults.parquet"
    labels.to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    from src.config import load_config

    out = ingest_labels(load_config())
    print(f"Wrote default labels to {out}")
