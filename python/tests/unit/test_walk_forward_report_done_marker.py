"""週の Walk-Forward レポートの済んだ印（#2950）

全部済んだ回が途中のファイルを消してから、スケジューラが成功を記録するまでの隙間で起き直すと、
補完の回が同じ週を頭から回し直し、同じ週の wf_summary が2つできた。済んだ回は途中のファイルに
済んだ印を残し、補完の回は同じ週・同じ条件の印があれば回さずに前のファイルの道を返す。
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from src.backtest.walk_forward_report import run_walk_forward_comparison_report
from src.domain.types import SymbolTask

_MOD = "src.backtest.walk_forward_report"
_SYMBOLS = ["AAA", "BBB", "CCC"]
_PREV_WEEK_SUMMARY = "wf_summary_20261105_010000.csv"


class _Killed(BaseException):
    """デプロイの起き直しでプロセスが消えたことの代わり。except Exception では捕まらない"""


class _Clock:
    """呼ぶたびに1分進む時計。回ごとに wf_summary の名前の時刻が違うようにする"""

    _n = 0

    @classmethod
    def now(cls, tz: Any = None) -> datetime:
        cls._n += 1
        return datetime(2026, 11, 12, 1, 0, 0) + timedelta(minutes=cls._n)


def _tasks() -> list[SymbolTask]:
    return [SymbolTask(market="us", symbol=s) for s in _SYMBOLS]


def _run(
    report_dir: Path,
    week_key: str,
    *,
    kill_in_comparison: bool = False,
    n_splits: int = 5,
) -> tuple[list[str], dict]:
    called: list[str] = []

    def _fake_wf(**kwargs):
        called.append(kwargs["symbol"])
        return None, None, pd.DataFrame({"total_return": [0.01, 0.03], "sharpe_ratio": [1.0, 1.0]})

    def _killed_comparison(*args, **kwargs):
        raise _Killed()

    extra: Any = (
        patch(f"{_MOD}._build_comparison", side_effect=_killed_comparison)
        if kill_in_comparison
        else nullcontext()
    )
    result: dict = {}
    with (
        patch(f"{_MOD}.run_backtest_walk_forward", side_effect=_fake_wf),
        patch(f"{_MOD}.get_results_dir", return_value=str(report_dir.parent)),
        patch(f"{_MOD}.ensure_dir", return_value=str(report_dir)),
        patch(f"{_MOD}.save_experiment_run"),
        patch(f"{_MOD}.week_key_at", return_value=week_key),
        patch(f"{_MOD}.datetime", _Clock),
        extra,
    ):
        try:
            result = run_walk_forward_comparison_report(_tasks(), n_splits=n_splits)
        except _Killed:
            pass
    return called, result


@pytest.fixture
def report_dir(tmp_path: Path) -> Path:
    path = tmp_path / "walk_forward_reports"
    path.mkdir()
    pd.DataFrame(
        {"total_return": [0.0, 0.0], "market": ["us", "us"], "symbol": ["AAA", "BBB"]}
    ).to_csv(path / _PREV_WEEK_SUMMARY, index=False)
    return path


def _summaries(report_dir: Path) -> list[str]:
    return sorted(p.name for p in report_dir.glob("wf_summary_*.csv"))


def test_finished_week_is_not_run_again(report_dir):
    called, first = _run(report_dir, "2026-W46")
    assert called == _SYMBOLS
    assert len(_summaries(report_dir)) == 2

    called, second = _run(report_dir, "2026-W46")

    # 済んだ印があるので1銘柄も回さず、新しい wf_summary も書かない
    assert called == []
    assert len(_summaries(report_dir)) == 2
    assert len(list(report_dir.glob("wf_comparison_*.csv"))) == 1
    assert second["summary_path"] == first["summary_path"]
    assert second["comparison_path"] == first["comparison_path"]
    assert second["markdown_path"] == first["markdown_path"]
    assert second["previous_path"] == first["previous_path"]
    assert second["success"] == 3
    assert second["total"] == 3
    # 済んだ印は同じ週の途中のファイルに残る
    assert (report_dir / "wf_partial_2026-W46.jsonl").exists()


def test_killed_after_summary_written_does_not_make_second_summary(report_dir):
    called, _ = _run(report_dir, "2026-W46", kill_in_comparison=True)
    assert called == _SYMBOLS
    # wf_summary は書かれ、比べの前に消えた
    written = [n for n in _summaries(report_dir) if n != _PREV_WEEK_SUMMARY]
    assert len(written) == 1

    called, result = _run(report_dir, "2026-W46")

    # 全銘柄が途中のファイルにあるので回さず、同じ週の wf_summary を2つにしない
    assert called == []
    assert _summaries(report_dir) == sorted([_PREV_WEEK_SUMMARY, written[0]])
    assert Path(result["summary_path"]).name == written[0]
    # 前の回には前の週の分を選び、同じ週の1つ目を選ばない
    assert Path(result["previous_path"]).name == _PREV_WEEK_SUMMARY
    comparison = pd.read_csv(result["comparison_path"])
    assert comparison["has_previous"].tolist() == [True, True, False]
    assert comparison["delta_total_return"].tolist()[:2] == pytest.approx([0.02, 0.02])

    # その後の補完の回も、済んだ印から同じ道を返す
    called, again = _run(report_dir, "2026-W46")
    assert called == []
    assert again["summary_path"] == result["summary_path"]


def test_other_conditions_after_finished_week_run_again(report_dir):
    _run(report_dir, "2026-W46")

    called, result = _run(report_dir, "2026-W46", n_splits=3)

    assert called == _SYMBOLS
    # 条件が週のジョブと違う回は wf_trial_ の名前で書き、wf_summary_ を増やさない（#3331）
    assert len(_summaries(report_dir)) == 2
    assert Path(result["summary_path"]).name.startswith("wf_trial_summary_")
    assert result["resumed"] == 0


def test_other_week_after_finished_week_runs_again(report_dir):
    _, first = _run(report_dir, "2026-W46")

    called, result = _run(report_dir, "2026-W47")

    assert called == _SYMBOLS
    assert len(_summaries(report_dir)) == 3
    assert result["previous_path"] == first["summary_path"]
    # 前の週の途中のファイルは今までどおり消す
    assert not (report_dir / "wf_partial_2026-W46.jsonl").exists()
    assert (report_dir / "wf_partial_2026-W47.jsonl").exists()
