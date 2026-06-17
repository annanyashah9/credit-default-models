"""Central configuration loader.

Every module reads paths, dates, URLs, and hyperparameters from ``config.yaml`` via
:func:`load_config` so that nothing is hardcoded in the pipeline code.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = "config.yaml"

# Sentinel values that are resolved to a concrete value at load time.
_TODAY_SENTINEL = "today"


def _resolve_dynamic_dates(cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve dynamic date sentinels (e.g. ``prices.end_date: "today"``) in place.

    The ``"today"`` sentinel becomes today's date in ISO ``YYYY-MM-DD`` form so that
    downstream code always receives a concrete, parseable date string.
    """
    prices = cfg.get("prices")
    if isinstance(prices, dict) and prices.get("end_date") == _TODAY_SENTINEL:
        prices["end_date"] = _dt.date.today().isoformat()
    return cfg


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the project configuration from a YAML file.

    Args:
        path: Path to the configuration file. Defaults to ``config.yaml`` in the
            current working directory.

    Returns:
        The parsed configuration as a nested dictionary, with dynamic date
        sentinels (such as ``prices.end_date: "today"``) resolved to concrete dates.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file does not contain a YAML mapping at the top level.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not isinstance(cfg, dict):
        raise ValueError(f"Config root must be a mapping, got {type(cfg).__name__}: {config_path}")

    return _resolve_dynamic_dates(cfg)
