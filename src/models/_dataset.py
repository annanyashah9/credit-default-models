"""Shared dataset helpers for the model tracks.

Out-of-time splitting is identical across the hazard and ML models, so it lives here to be
imported by both rather than duplicated.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def split_out_of_time(
    panel: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the panel into out-of-time train/test at ``split.train_test_cutoff``.

    Train = observations on or before the cutoff; test = strictly after. Never a random
    split — this is the project's non-negotiable validation rule.
    """
    cutoff = pd.Timestamp(cfg["split"]["train_test_cutoff"])
    obs = pd.to_datetime(panel["obs_date"])
    train = panel[obs <= cutoff].copy()
    test = panel[obs > cutoff].copy()
    return train, test
