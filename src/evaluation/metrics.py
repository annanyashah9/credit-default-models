"""Shared metrics harness.

One implementation, used identically across all three models, so the comparison is
apples-to-apples. Reports discrimination (Gini/Accuracy Ratio, AUC, KS) and calibration
(reliability curve, Brier), with explicit handling of rare-event class imbalance (base rate
and positive counts are always reported; raw accuracy never is).

All models are scored on the out-of-time test split. Every metric is robust to degenerate
inputs (no positives or no negatives) — it returns NaN rather than raising, which is exactly
what surfaces when the free-data price-covered subset has too few defaults.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve


def _clean(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    """Coerce to float arrays and drop rows where either value is missing."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(yt) | np.isnan(yp))
    return yt[mask], yp[mask]


def _both_classes(y_true: np.ndarray) -> bool:
    """True only if both classes are present (required for AUC/KS)."""
    return y_true.size > 0 and 0 < int(y_true.sum()) < y_true.size


def discrimination(y_true: Any, y_pred: Any) -> dict[str, float]:
    """AUC, Gini (= Accuracy Ratio = 2*AUC - 1), and KS statistic.

    Returns NaNs if both classes are not present.
    """
    yt, yp = _clean(y_true, y_pred)
    if not _both_classes(yt):
        return {"auc": np.nan, "gini": np.nan, "ks": np.nan}
    auc = float(roc_auc_score(yt, yp))
    fpr, tpr, _ = roc_curve(yt, yp)
    ks = float(np.max(tpr - fpr))
    return {"auc": auc, "gini": 2.0 * auc - 1.0, "ks": ks}


def calibration(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Brier score (mean squared error of the probability forecast)."""
    yt, yp = _clean(y_true, y_pred)
    if yt.size == 0:
        return {"brier": np.nan}
    return {"brier": float(brier_score_loss(yt, yp))} if _both_classes(yt) else {
        "brier": float(np.mean((yp - yt) ** 2))
    }


def reliability_table(y_true: Any, y_pred: Any, n_bins: int = 10) -> pd.DataFrame:
    """Binned reliability data: mean predicted probability vs observed default frequency.

    Bins are equal-width over [0, 1]; empty bins are omitted.
    """
    yt, yp = _clean(y_true, y_pred)
    cols = ["bin", "mean_pred", "frac_pos", "count"]
    if yt.size == 0:
        return pd.DataFrame(columns=cols)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(yp, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        sel = idx == b
        if not sel.any():
            continue
        rows.append(
            {"bin": b, "mean_pred": float(yp[sel].mean()),
             "frac_pos": float(yt[sel].mean()), "count": int(sel.sum())}
        )
    return pd.DataFrame(rows, columns=cols)


def summarize(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Full per-model metric row: size, imbalance, discrimination, calibration."""
    yt, yp = _clean(y_true, y_pred)
    n = int(yt.size)
    n_pos = int(yt.sum()) if n else 0
    row: dict[str, float] = {
        "n": n,
        "n_pos": n_pos,
        "base_rate": (n_pos / n) if n else np.nan,
    }
    row.update(discrimination(yt, yp))
    row.update(calibration(yt, yp))
    return row


def evaluate_scores(
    df: pd.DataFrame, pd_col: str, split: str = "test"
) -> dict[str, float]:
    """Evaluate one model's scores on a given split (default: out-of-time test)."""
    sub = df[df["split"] == split] if "split" in df.columns else df
    return summarize(sub["label"], sub[pd_col])


# --------------------------------------------------------------------------- #
# Orchestration: assemble the comparison tables from the three score files.
# --------------------------------------------------------------------------- #


def _interim_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["data_interim"])


def _reports_dir(cfg: dict[str, Any]) -> Path:
    path = Path(cfg["paths"]["reports"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _assign_split(obs_date: pd.Series, cfg: dict[str, Any]) -> pd.Series:
    cutoff = pd.Timestamp(cfg["split"]["train_test_cutoff"])
    return np.where(pd.to_datetime(obs_date) > cutoff, "test", "train")


def _merton_with_labels(cfg: dict[str, Any], panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join the panel label onto Merton scores and tag the out-of-time split."""
    interim = _interim_dir(cfg)
    merton = pd.read_parquet(interim / "merton_scores.parquet")
    if panel is None:
        panel = pd.read_parquet(interim / "feature_panel.parquet")
    merton = merton.merge(
        panel[["cik", "obs_date", "label"]], on=["cik", "obs_date"], how="left"
    )
    merton["split"] = _assign_split(merton["obs_date"], cfg)
    return merton


def compare_models(
    cfg: dict[str, Any],
    merton: pd.DataFrame | None = None,
    hazard: pd.DataFrame | None = None,
    ml: pd.DataFrame | None = None,
    panel: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Build the two out-of-time comparison tables and save them to artifacts/reports.

    Returns a dict with ``full`` (hazard vs ML-accounting on the full sample) and
    ``price_covered`` (Merton vs hazard vs ML-accounting vs ML-full on the common, identical
    set of price-covered test rows).
    """
    interim = _interim_dir(cfg)
    if merton is None:
        merton = _merton_with_labels(cfg, panel)
    if hazard is None:
        hazard = pd.read_parquet(interim / "hazard_scores.parquet")
    if ml is None:
        ml = pd.read_parquet(interim / "ml_scores.parquet")
    ml_acc = ml[ml["view"] == "accounting"]
    ml_full = ml[ml["view"] == "full"]

    # Table 1 — full out-of-time test sample.
    full_rows = {
        "hazard": evaluate_scores(hazard, "hazard_pd"),
        "ml_accounting": evaluate_scores(ml_acc, "ml_pd"),
    }
    full_tbl = pd.DataFrame(full_rows).T

    # Table 2 — price-covered test subset, on the identical set of (cik, obs_date) rows.
    def _test_keyed(df: pd.DataFrame, col: str) -> pd.DataFrame:
        d = df[df["split"] == "test"][["cik", "obs_date", "label", col]].rename(columns={col: "pd"})
        return d.dropna(subset=["pd"])

    parts = {
        "merton": _test_keyed(merton, "merton_pd"),
        "hazard": _test_keyed(hazard, "hazard_pd"),
        "ml_accounting": _test_keyed(ml_acc, "ml_pd"),
        "ml_full": _test_keyed(ml_full, "ml_pd"),
    }
    # Intersect over models that actually have rows, so an absent model (e.g. a degenerate
    # ml_full) doesn't collapse the comparison for the models that are present.
    common = None
    for d in parts.values():
        if d.empty:
            continue
        keys = set(map(tuple, d[["cik", "obs_date"]].to_numpy()))
        common = keys if common is None else (common & keys)
    common = common or set()

    pc_rows = {}
    for name, d in parts.items():
        mask = d[["cik", "obs_date"]].apply(tuple, axis=1).isin(common)
        sub = d[mask]
        pc_rows[name] = summarize(sub["label"], sub["pd"])
    price_tbl = pd.DataFrame(pc_rows).T

    reports = _reports_dir(cfg)
    full_tbl.to_csv(reports / "metrics_full.csv")
    price_tbl.to_csv(reports / "metrics_price_covered.csv")

    print("=== Out-of-time metrics — full sample (hazard vs ML-accounting) ===")
    print(full_tbl.to_string())
    print(f"\n=== Out-of-time metrics — price-covered subset (n_common={len(common)}) ===")
    print(price_tbl.to_string())
    return {"full": full_tbl, "price_covered": price_tbl}


def plot_reports(
    comparisons: dict[str, pd.DataFrame],
    scored: dict[str, tuple[Any, Any]],
    cfg: dict[str, Any],
) -> list[Path]:
    """Save ROC-overlay and reliability-diagram PNGs (headless) for each model in ``scored``.

    ``scored`` maps a model label -> (y_true, y_pred) on the test split.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reports = _reports_dir(cfg)
    paths: list[Path] = []

    # ROC overlay.
    fig, ax = plt.subplots(figsize=(5, 5))
    for label, (yt, yp) in scored.items():
        yt_c, yp_c = _clean(yt, yp)
        if not _both_classes(yt_c):
            continue
        fpr, tpr, _ = roc_curve(yt_c, yp_c)
        ax.plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(yt_c, yp_c):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC — out-of-time test"); ax.legend(loc="lower right", fontsize=8)
    roc_path = reports / "roc_overlay.png"
    fig.tight_layout(); fig.savefig(roc_path, dpi=120); plt.close(fig)
    paths.append(roc_path)

    # Reliability diagram.
    fig, ax = plt.subplots(figsize=(5, 5))
    for label, (yt, yp) in scored.items():
        tbl = reliability_table(yt, yp)
        if not tbl.empty:
            ax.plot(tbl["mean_pred"], tbl["frac_pos"], marker="o", label=label)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("Mean predicted PD"); ax.set_ylabel("Observed default frequency")
    ax.set_title("Reliability — out-of-time test"); ax.legend(loc="upper left", fontsize=8)
    rel_path = reports / "reliability.png"
    fig.tight_layout(); fig.savefig(rel_path, dpi=120); plt.close(fig)
    paths.append(rel_path)
    return paths


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    compare_models(cfg)
    print(f"\nWrote metric tables to {_reports_dir(cfg)}")
