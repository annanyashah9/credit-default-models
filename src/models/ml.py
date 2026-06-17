"""Machine learning model — LightGBM, in two honest feature views.

The project goal is gradient-boosted trees on financial ratios + market variables, with the
Merton distance-to-default fed in as a feature. Under the free-data constraint, market
variables and the Merton DtD exist only for the price-covered subset, so we build two views
to avoid a survivorship/missing-data artifact:

  * **accounting** — the 7 accounting ratios on the FULL unbiased sample (comparable to the
    hazard model);
  * **full** — ratios + market variables + Merton ``distance_to_default`` on the PRICE-COVERED
    subset, where both classes carry those features (comparable to Merton there).

Both are trained out-of-time. Early stopping uses a validation slice carved from the latest
train year, never the test years, so there is no test leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models._dataset import split_out_of_time
from src.models.hazard import HAZARD_FEATURES

ACCOUNTING_FEATURES = list(HAZARD_FEATURES)
MARKET_FEATURES = ["equity_vol", "trailing_return", "equity_value"]
FULL_FEATURES = ACCOUNTING_FEATURES + MARKET_FEATURES + ["distance_to_default"]

SCORE_COLUMNS = ["cik", "obs_date", "ml_pd", "label", "split", "view"]


def _interim_dir(cfg: dict[str, Any]) -> Path:
    """Interim output directory, created if missing."""
    path = Path(cfg["paths"]["data_interim"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _lgbm_params(cfg: dict[str, Any]) -> dict[str, Any]:
    """LightGBM parameters from ``models.ml`` config."""
    ml = cfg.get("models", {}).get("ml", {})
    params = {
        "objective": ml.get("objective", "binary"),
        "learning_rate": ml.get("learning_rate", 0.05),
        "num_leaves": ml.get("num_leaves", 31),
        "max_depth": ml.get("max_depth", -1),
        "n_estimators": ml.get("n_estimators", 500),
        "min_child_samples": ml.get("min_child_samples", 50),
        "subsample": ml.get("subsample", 0.8),
        "colsample_bytree": ml.get("colsample_bytree", 0.8),
        "random_state": ml.get("random_state", 42),
        "n_jobs": 1,  # deterministic
        "verbose": -1,
    }
    if ml.get("scale_pos_weight") is not None:
        params["scale_pos_weight"] = ml["scale_pos_weight"]
    return params


def temporal_valid_split(
    train: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve an early-stopping validation slice from the latest year of the train set.

    The validation rows are the most recent observation date within the train period — always
    on or before the train/test cutoff, so the test years are never touched. If the train set
    has only one observation date (or no positives to validate on), returns ``(train, empty)``
    to signal "no early stopping".
    """
    obs = pd.to_datetime(train["obs_date"])
    unique_dates = sorted(obs.unique())
    if len(unique_dates) < 2:
        return train, train.iloc[0:0]
    last = unique_dates[-1]
    fit = train[obs < last].copy()
    valid = train[obs == last].copy()
    # Need both classes present in fit and valid for early stopping to be meaningful.
    if fit["label"].nunique() < 2 or valid.empty or valid["label"].nunique() < 2:
        return train, train.iloc[0:0]
    return fit, valid


def train_lgbm(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cfg: dict[str, Any],
) -> lgb.LGBMClassifier:
    """Fit a LightGBM classifier, with early stopping when a validation slice is provided."""
    model = lgb.LGBMClassifier(**_lgbm_params(cfg))
    if X_val is not None and len(X_val) > 0:
        rounds = int(cfg.get("models", {}).get("ml", {}).get("early_stopping_rounds", 50))
        model.fit(
            X_fit,
            y_fit,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(rounds, verbose=False), lgb.log_evaluation(0)],
        )
    else:
        model.fit(X_fit, y_fit)
    return model


def run_view(
    panel: pd.DataFrame, features: list[str], view: str, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train one feature view out-of-time and return its scores and feature importances.

    For the ``full`` view the panel is first restricted to the price-covered subset (rows with
    all market and Merton features present), so the missing-feature survivorship artifact cannot
    arise. Returns ``(scores, importances)``; ``scores`` has :data:`SCORE_COLUMNS`.
    """
    data = panel[panel["label"].notna()].copy()
    data["label"] = data["label"].astype(int)
    if view == "full":
        data = data.dropna(subset=features)

    train, test = split_out_of_time(data, cfg)

    empty_scores = pd.DataFrame(columns=SCORE_COLUMNS)
    empty_imp = pd.DataFrame(columns=["view", "feature", "importance"])
    if train.empty or train["label"].nunique() < 2:
        print(
            f"ML[{view}]: skipped — train has {int(train['label'].sum())} defaults / "
            f"{len(train)} rows (need both classes). Common for the full view on small/"
            "price-covered samples."
        )
        return empty_scores, empty_imp

    fit, valid = temporal_valid_split(train, cfg)

    model = train_lgbm(
        fit[features], fit["label"], valid[features], valid["label"], cfg
    )

    parts = []
    for name, part in [("train", train), ("test", test)]:
        out = part[["cik", "obs_date", "label"]].copy()
        out["ml_pd"] = model.predict_proba(part[features])[:, 1] if len(part) else []
        out["split"] = name
        out["view"] = view
        parts.append(out)
    scores = pd.concat(parts, ignore_index=True)[SCORE_COLUMNS]

    importances = pd.DataFrame(
        {"view": view, "feature": features, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)

    n_def_tr, n_def_te = int(train["label"].sum()), int(test["label"].sum())
    print(
        f"ML[{view}]: train n={len(train)} (def={n_def_tr}), test n={len(test)} (def={n_def_te}); "
        f"rows used={len(data)}."
    )
    return scores, importances


def run_ml(cfg: dict[str, Any], panel: pd.DataFrame | None = None) -> Path:
    """Train both ML views and write ``ml_scores.parquet`` and ``ml_importances.parquet``.

    Merges the Merton ``distance_to_default`` into the panel by (cik, obs_date) for the full
    view. Loads ``feature_panel.parquet`` and ``merton_scores.parquet`` if not provided.

    Returns:
        Path to the written ``ml_scores.parquet``.
    """
    interim = _interim_dir(cfg)
    if panel is None:
        panel = pd.read_parquet(interim / "feature_panel.parquet")
        merton_path = interim / "merton_scores.parquet"
        if merton_path.is_file():
            merton = pd.read_parquet(merton_path)[["cik", "obs_date", "distance_to_default"]]
            panel = panel.merge(merton, on=["cik", "obs_date"], how="left")
    if "distance_to_default" not in panel.columns:
        panel["distance_to_default"] = np.nan

    acc_scores, acc_imp = run_view(panel, ACCOUNTING_FEATURES, "accounting", cfg)
    full_scores, full_imp = run_view(panel, FULL_FEATURES, "full", cfg)

    scores = pd.concat([acc_scores, full_scores], ignore_index=True)
    importances = pd.concat([acc_imp, full_imp], ignore_index=True)

    out_path = interim / "ml_scores.parquet"
    scores.to_parquet(out_path, index=False)
    importances.to_parquet(interim / "ml_importances.parquet", index=False)
    return out_path


if __name__ == "__main__":
    from src.config import load_config

    out = run_ml(load_config())
    print(f"Wrote ML scores to {out}")
