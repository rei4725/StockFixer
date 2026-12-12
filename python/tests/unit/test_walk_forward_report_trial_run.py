"""全銘柄の回の後の試しの回で、読む側が全銘柄の wf_summary を読む（#3163）

全銘柄の回が済んだ後に同じ週・同じフォルダで試しの回（--limit-symbols か --as-of-date）を
流すと、試しの回は名前の新しい数銘柄の wf_summary を書き、月報・流れの表・翌週の比べが
そちらを読んだ。試しの回の出力は wf_summary_ で始まらない名前で書き、読む側は変えない。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pandas as pd
import pytest

from src.backtest.walk_forward_report import (
    _find_latest_summary_csv,
    run_walk_forward_comparison_report,
)
from src.domain.types import SymbolTask
from src.reporting.walk_forward_trend import load_walk_forward_summaries
from src.utils.wf_summary import load_latest_wf_summary

_MOD = "src.backtest.walk_forward_report"
_SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]
_WEEK = "2026-W46"


class _Clock:
    """呼ぶたびに1分進む時計。回ごとに wf_summary の名前の時刻が違うようにする"""

    _n = 0

    @classmethod
    def now(cls, tz: Any = None) -> datetime:
        cls._n += 1
        return datetime(2026, 11, 12, 1, 0, 0) + timedelta(minutes=cls._n)


def _run(
    report_dir: Path,
    *,
    limit_symbols: Optional[int] = None,
    symbols: Optional[list[str]] = None,
) -> dict:
    def _fake_wf(**kwargs):
        return None, None, pd.DataFrame({"total_return": [0.01, 0.03], "sharpe_ratio": [1.0, 1.0]})

    tasks = [SymbolTask(market="us", symbol=s) for s in (symbols or _SYMBOLS)]
    with (
        patch(f"{_MOD}.run_backtest_walk_forward", side_effect=_fake_wf),
        patch(f"{_MOD}.get_results_dir", return_value=str(report_dir.parent)),
        patch(f"{_MOD}.ensure_dir", return_value=str(report_dir)),
        patch(f"{_MOD}.save_experiment_run"),
        patch(f"{_MOD}.week_key_at", return_value=_WEEK),
        patch(f"{_MOD}.datetime", _Clock),
    ):
        return run_walk_forward_comparison_report(tasks, limit_symbols=limit_symbols)


@pytest.fixture
def report_dir(tmp_path: Path) -> Path:
    path = tmp_path / "walk_forward_reports"
    path.mkdir()
    return path


def _assert_readers_pick_full(report_dir: Path, full: dict) -> None:
    full_name = Path(full["summary_path"]).name
    # 月報と昇格ゲートが読む最新の wf_summary
    df, name = load_latest_wf_summary(report_dir)
    assert name == full_name
    assert df is not None and df["symbol"].tolist() == _SYMBOLS
    # 流れの表は全銘柄の回の1つだけを読む
    runs = load_walk_forward_summaries(str(report_dir))
    assert [len(df) for _, df in runs] == [len(_SYMBOLS)]
    # 翌週の回が比べる前の回
    latest = _find_latest_summary_csv(report_dir)
    assert latest is not None and latest.name == full_name


def test_limited_trial_after_full_run_keeps_full_summary_latest(report_dir):
    full = _run(report_dir)
    assert full["total"] == 4

    trial = _run(report_dir, limit_symbols=2)

    assert trial["total"] == 2
    assert Path(trial["summary_path"]).exists()
    assert Path(trial["summary_path"]) != Path(full["summary_path"])
    _assert_readers_pick_full(report_dir, full)


def test_other_universe_trial_after_full_run_keeps_full_summary_latest(report_dir):
    full = _run(report_dir)

    # --as-of-date の代わり。全銘柄より少ない対象の組の回
    trial = _run(report_dir, symbols=["AAA", "BBB", "CCC"])

    assert trial["total"] == 3
    assert Path(trial["summary_path"]).exists()
    _assert_readers_pick_full(report_dir, full)


def test_trial_compares_with_full_summary(report_dir):
    full = _run(report_dir)

    trial = _run(report_dir, limit_symbols=2)

    # 試しの回の比べの前の回は、全銘柄の回の wf_summary
    assert trial["previous_path"] == full["summary_path"]
    assert Path(trial["comparison_path"]).exists()
    assert Path(trial["markdown_path"]).exists()
