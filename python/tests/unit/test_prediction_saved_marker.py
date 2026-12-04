"""予想の保存の終わりの印を読めない・書けない・消せないときの OSError の枝（#2543）。

印の置き場をディレクトリに向けて OSError を起こす。ディレクトリを開く・消すときの
例外の型は OS で違う（Windows は PermissionError、Linux は IsADirectoryError）ので、
型でなく「投げない・戻りの値・logger.error の回数」で確かめる。
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from src.orchestration.jobs import prediction_saved_marker as marker


@pytest.fixture
def results_dir(tmp_path: Path):
    """results の置き場を tmp_path に向け、本物の results/ に触れない。"""
    with patch.object(marker, "get_results_dir", return_value=str(tmp_path)):
        yield tmp_path


@pytest.fixture
def marker_is_dir(results_dir: Path):
    """印の置き場をファイルでなくディレクトリに向ける。"""
    path = results_dir / "marker_dir"
    path.mkdir()
    with patch.object(marker, "_marker_path", return_value=str(path)):
        yield path


def test_read_unreadable_returns_empty_and_logs_error(marker_is_dir: Path) -> None:
    """読めないときは投げずに空（8:50 の新規を止める側）を返し、error を1回残す"""
    with patch.object(marker, "logger") as logger:
        assert marker.read_prediction_saved_day() == ""
    assert logger.error.call_count == 1


def test_mark_unwritable_does_not_raise_and_logs_error(marker_is_dir: Path) -> None:
    """書けないときは投げずに続け（[3/6] を止めない）、error を1回残す"""
    with patch.object(marker, "logger") as logger:
        marker.mark_prediction_saved()
    assert logger.error.call_count == 1
    assert marker_is_dir.is_dir()


def test_clear_unremovable_does_not_raise_and_logs_error(marker_is_dir: Path) -> None:
    """消せないときは投げずに続け（[3/6] を止めない）、error を1回残す"""
    with patch.object(marker, "logger") as logger:
        marker.clear_prediction_saved_marker()
    assert logger.error.call_count == 1
    assert marker_is_dir.is_dir()


def test_read_missing_returns_empty_without_error(results_dir: Path) -> None:
    """印が無いときは空を返し、error を残さない（読めないときとの違い）"""
    path = results_dir / "missing.txt"
    with (
        patch.object(marker, "_marker_path", return_value=str(path)),
        patch.object(marker, "logger") as logger,
    ):
        assert marker.read_prediction_saved_day() == ""
    logger.error.assert_not_called()
