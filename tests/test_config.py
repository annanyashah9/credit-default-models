"""Tests for the configuration loader."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from src.config import load_config


def _write_cfg(tmp_path: Path, body: str) -> Path:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(body, encoding="utf-8")
    return cfg_file


def test_load_config_parses_mapping(tmp_path: Path) -> None:
    cfg_file = _write_cfg(tmp_path, "edgar:\n  user_agent: test-agent\nseed: 7\n")
    cfg = load_config(cfg_file)
    assert cfg["edgar"]["user_agent"] == "test-agent"
    assert cfg["seed"] == 7


def test_today_sentinel_is_resolved(tmp_path: Path) -> None:
    cfg_file = _write_cfg(tmp_path, "prices:\n  end_date: today\n")
    cfg = load_config(cfg_file)
    assert cfg["prices"]["end_date"] == dt.date.today().isoformat()


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_non_mapping_root_raises(tmp_path: Path) -> None:
    cfg_file = _write_cfg(tmp_path, "- just\n- a\n- list\n")
    with pytest.raises(ValueError):
        load_config(cfg_file)
