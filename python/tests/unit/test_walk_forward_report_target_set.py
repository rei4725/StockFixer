"""週の Walk-Forward レポートの印を対象の銘柄の組で分ける（#3152）

途中のファイルの済んだ印・書き始めの印は対象の銘柄の組を見ず、同じ週に --limit-symbols や
--as-of-date の回を流すと、週のジョブが数銘柄の結果を返したり、全銘柄の wf_summary を
上書きしたり、途中のファイルの済んだ行を消したりした。印は対象の組が同じ回のときだけ使い、
途中のファイルの済んだ行は対象の外の銘柄の分も残す。
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pandas as pd
import pytest

from src.backtest.walk_forward_report import run_walk_forward_comparison_report
from src.domain.types import SymbolTask

_MOD = "src.backtest.walk_forward_report"
_SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]
_WEEK = "2026-W46"


class _Killed(BaseException):
    """デプロイの起き直しでプロセスが消えたことの代わり。except Exception では捕まらない"""


class _Clock:
    """呼ぶたびに1分進む時計。回ごとに wf_summary の名前の時刻が違うようにする"""

    _n = 0

    @classmethod
    def now(cls, tz: Any = None) -> datetime:
        cls._n += 1
        return datetime(2026, 11, 12, 1, 0, 0) + timedelta(minutes=cls._n)


def _tasks(symbols: Optional[list[str]] = None) -> list[SymbolTask]:
    return [SymbolTask(market="us", symbol=s) for s in (symbols or _SYMBOLS)]


def _run(
    report_dir: Path,
    *,
    limit_symbols: Optional[int] = None,
    symbols: Optional[list[str]] = None,
    kill_at: Optional[str] = None,
    kill_in_comparison: bool = False,
) -> tuple[list[str], dict]:
    called: list[str] = []

    def _fake_wf(**kwargs):
        symbol = kwargs["symbol"]
        if symbol == kill_at:
            raise _Killed()
        called.append(symbol)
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
        patch(f"{_MOD}.week_key_at", return_value=_WEEK),
        patch(f"{_MOD}.datetime", _Clock),
        extra,
    ):
        try:
            result = run_walk_forward_comparison_report(
                _tasks(symbols), limit_symbols=limit_symbols
            )
        except _Killed:
            pass
    return called, result


@pytest.fixture
def report_dir(tmp_path: Path) -> Path:
    path = tmp_path / "walk_forward_reports"
    path.mkdir()
    return path


def _summaries(report_dir: Path) -> list[Path]:
    return sorted(report_dir.glob("wf_summary_*.csv"))


def test_full_run_after_limited_run_covers_all_symbols(report_dir):
    called, limited = _run(report_dir, limit_symbols=2)
    assert called == ["AAA", "BBB"]
    assert limited["total"] == 2

    called, result = _run(report_dir)

    # 試しの回の済んだ印を使わず、残りの銘柄を回して全銘柄の wf_summary を書く
    assert called == ["CCC", "DDD"]
    assert result["total"] == 4
    assert result["success"] == 4
    assert result["summary_path"] != limited["summary_path"]
    df = pd.read_csv(result["summary_path"])
    assert df["symbol"].tolist() == _SYMBOLS


def test_full_run_after_other_universe_run_covers_all_symbols(report_dir):
    # --as-of-date で対象の組が違う回の済んだ印も使わない
    called, _ = _run(report_dir, symbols=["AAA", "BBB", "CCC"])
    assert called == ["AAA", "BBB", "CCC"]

    called, result = _run(report_dir)

    assert called == ["DDD"]
    assert pd.read_csv(result["summary_path"])["symbol"].tolist() == _SYMBOLS


def test_limited_run_in_the_middle_keeps_done_rows(report_dir):
    called, _ = _run(report_dir, kill_at="CCC")
    assert called == ["AAA", "BBB"]

    called, _ = _run(report_dir, limit_symbols=1)
    # AAA は済んでいるので試しの回も回さない
    assert called == []

    called, result = _run(report_dir)

    # 試しの回を挟んでも、済んだ AAA・BBB を回し直さない
    assert called == ["CCC", "DDD"]
    assert result["resumed"] == 2
    assert pd.read_csv(result["summary_path"])["symbol"].tolist() == _SYMBOLS


def test_other_target_run_does_not_overwrite_full_summary(report_dir):
    called, _ = _run(report_dir, kill_in_comparison=True)
    assert called == _SYMBOLS
    written = _summaries(report_dir)
    assert len(written) == 1
    full_summary = written[0]

    _, limited = _run(report_dir, limit_symbols=2)

    # 試しの回は別の名前で書き、全銘柄の回の wf_summary を縮めない
    assert Path(limited["summary_path"]) != full_summary
    assert pd.read_csv(full_summary)["symbol"].tolist() == _SYMBOLS

    called, result = _run(report_dir)

    # 全銘柄の補完の回は、書き始めの印から同じ名前を使い回す（#2950）
    assert called == []
    assert Path(result["summary_path"]) == full_summary
    assert pd.read_csv(full_summary)["symbol"].tolist() == _SYMBOLS
    assert result["total"] == 4
