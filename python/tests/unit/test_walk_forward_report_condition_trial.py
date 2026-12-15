"""条件が週のジョブと違う回は試しの回として扱う（#3331）

同じ週・同じフォルダで条件の違う回（--ensemble・--n-splits・--slippage など）を流すと、
途中のファイルを条件の違う頭で書き直して本番の回の済んだ行と印を消し、出力を
wf_summary_ の名前で書いて月報・流れの表・翌週の比べに読ませた。条件の違う回は
途中のファイルを読まず書き直さず、出力を wf_trial_ の名前で書く。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pandas as pd
import pytest

from src.backtest.walk_forward_progress import load_partial_state, partial_path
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
# 週のジョブ（orchestration/jobs/weekly.py）が渡す条件と、関数の既定
_WEEKLY_PARAMS = {
    "model_type": "XGBoostModel",
    "source": "file",
    "n_splits": 5,
    "threshold": 0.0,
    "initial_cash": 1_000_000,
    "fee_rate": 0.001,
    "slippage": None,
    "ensemble": False,
}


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
    calls: Optional[list[str]] = None,
    fail_on: Optional[str] = None,
    **kwargs: Any,
) -> dict:
    def _fake_wf(**wf_kwargs):
        if calls is not None:
            calls.append(wf_kwargs["symbol"])
        if fail_on is not None and wf_kwargs["symbol"] == fail_on:
            raise KeyboardInterrupt("回が消えた")
        return None, None, pd.DataFrame({"total_return": [0.01, 0.03], "sharpe_ratio": [1.0, 1.0]})

    tasks = [SymbolTask(market="us", symbol=s) for s in _SYMBOLS]
    with (
        patch(f"{_MOD}.run_backtest_walk_forward", side_effect=_fake_wf),
        patch(f"{_MOD}.get_results_dir", return_value=str(report_dir.parent)),
        patch(f"{_MOD}.ensure_dir", return_value=str(report_dir)),
        patch(f"{_MOD}.save_experiment_run"),
        patch(f"{_MOD}.week_key_at", return_value=_WEEK),
        patch(f"{_MOD}.datetime", _Clock),
    ):
        return run_walk_forward_comparison_report(tasks, **kwargs)


@pytest.fixture
def report_dir(tmp_path: Path) -> Path:
    path = tmp_path / "walk_forward_reports"
    path.mkdir()
    return path


def _assert_readers_pick_full(report_dir: Path, full: dict) -> None:
    full_name = Path(full["summary_path"]).name
    df, name = load_latest_wf_summary(report_dir)
    assert name == full_name
    assert df is not None and df["symbol"].tolist() == _SYMBOLS
    runs = load_walk_forward_summaries(str(report_dir))
    assert len(runs) == 1
    latest = _find_latest_summary_csv(report_dir)
    assert latest is not None and latest.name == full_name


def test_weekly_job_params_match_weekly_job_call():
    from src.backtest import walk_forward_report

    assert getattr(walk_forward_report, "WEEKLY_JOB_PARAMS", None) == _WEEKLY_PARAMS


def test_full_run_keeps_wf_summary_name(report_dir):
    full = _run(report_dir)

    assert Path(full["summary_path"]).name.startswith("wf_summary_")
    assert Path(full["comparison_path"]).name.startswith("wf_comparison_")


@pytest.mark.parametrize(
    "condition",
    [{"ensemble": True}, {"slippage": 0.0}, {"n_splits": 3}, {"model_type": "LightGBMModel"}],
)
def test_condition_trial_after_full_run_keeps_full_summary_latest(report_dir, condition):
    full = _run(report_dir)

    trial = _run(report_dir, **condition)

    assert trial["total"] == len(_SYMBOLS)
    assert Path(trial["summary_path"]).name.startswith("wf_trial_summary_")
    assert Path(trial["comparison_path"]).name.startswith("wf_trial_comparison_")
    _assert_readers_pick_full(report_dir, full)
    # 本番の回の済んだ印は残り、補完の回は回さずに前の戻り値を返す
    calls: list[str] = []
    again = _run(report_dir, calls=calls)
    assert calls == []
    assert again["summary_path"] == full["summary_path"]


def test_condition_trial_during_full_run_keeps_done_rows(report_dir):
    # 本番の回が CCC で消えた（AAA・BBB は済んだ）
    with pytest.raises(KeyboardInterrupt):
        _run(report_dir, fail_on="CCC")
    progress = partial_path(report_dir, _WEEK)
    before = progress.read_text(encoding="utf-8")

    _run(report_dir, ensemble=True)

    # 条件の違う回は途中のファイルを書き直さない
    assert progress.read_text(encoding="utf-8") == before
    state = load_partial_state(progress, dict(_WEEKLY_PARAMS))
    assert [r["symbol"] for r in state.rows] == ["AAA", "BBB"]

    calls: list[str] = []
    resumed = _run(report_dir, calls=calls)
    assert calls == ["CCC", "DDD"]
    assert resumed["resumed"] == 2
    assert Path(resumed["summary_path"]).name.startswith("wf_summary_")
    _assert_readers_pick_full(report_dir, resumed)


def test_condition_trial_after_full_run_keeps_done_mark(report_dir):
    full = _run(report_dir)
    progress = partial_path(report_dir, _WEEK)

    _run(report_dir, slippage=0.0)

    state = load_partial_state(progress, dict(_WEEKLY_PARAMS), None)
    assert any("_done" in m for m in state.marks)
    assert Path(full["summary_path"]).exists()
