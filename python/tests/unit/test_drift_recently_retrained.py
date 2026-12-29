"""drift_check._is_recently_retrained の直のテスト（#3924）。

get_models_dir を tmp_path に向け、<market>_<symbol>/ に2つの .joblib を書いて
os.utime で更新時刻を決め、関数を直に呼ぶ。境の7日ちょうどは時計のずれで
揺れるので使わない。
"""

import os
import time
from pathlib import Path

import pytest

from src.orchestration.jobs.drift_check import _is_recently_retrained

_DAY = 24 * 60 * 60
_NAMES = ("StockXGBoostModel", "StockLightGBMModel")


@pytest.fixture
def models_dir(monkeypatch, tmp_path) -> Path:
    """get_models_dir を tmp_path の下の models に向ける（models_dir_isolation.py と同じ場所）。"""
    path = tmp_path / "models"
    path.mkdir()
    monkeypatch.setattr("src.utils.data_path_utils.get_models_dir", lambda: str(path))
    return path


def _write_model(models_dir: Path, folder: str, name: str, days_ago: float) -> None:
    subdir = models_dir / folder
    subdir.mkdir(exist_ok=True)
    path = subdir / f"{name}.joblib"
    path.write_bytes(b"x")
    ts = time.time() - days_ago * _DAY
    os.utime(path, (ts, ts))


def test_both_files_fresh_returns_true(models_dir: Path) -> None:
    for name in _NAMES:
        _write_model(models_dir, "jp_7203", name, days_ago=1)

    assert _is_recently_retrained("jp", "7203") is True


@pytest.mark.parametrize("stale_name", _NAMES)
def test_one_file_stale_returns_false(models_dir: Path, stale_name: str) -> None:
    for name in _NAMES:
        days = 8 if name == stale_name else 1
        _write_model(models_dir, "jp_7203", name, days_ago=days)

    assert _is_recently_retrained("jp", "7203") is False


@pytest.mark.parametrize("present_name", _NAMES)
def test_only_one_file_present_returns_false(models_dir: Path, present_name: str) -> None:
    _write_model(models_dir, "jp_7203", present_name, days_ago=1)

    assert _is_recently_retrained("jp", "7203") is False


def test_missing_folder_returns_false(models_dir: Path) -> None:
    assert _is_recently_retrained("jp", "7203") is False


def test_other_symbol_fresh_does_not_count(models_dir: Path) -> None:
    for name in _NAMES:
        _write_model(models_dir, "jp_6758", name, days_ago=1)
        _write_model(models_dir, "us_7203", name, days_ago=1)

    assert _is_recently_retrained("jp", "7203") is False
    assert _is_recently_retrained("jp", "6758") is True
