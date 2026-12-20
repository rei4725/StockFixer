"""週の Walk-Forward レポートの続きの回で、失敗の行の銘柄を回し直す（#3759）

途中のファイルの error の行を済みに数えると、DB の接続などの一時の失敗の銘柄が、同じ週の
補完の回で一度も回し直されず、失敗のまま wf_summary に書かれる。
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.backtest.walk_forward_progress import partial_path, start_partial
from src.backtest.walk_forward_report import WEEKLY_JOB_PARAMS, run_walk_forward_comparison_report
from src.domain.types import SymbolTask

_MOD = "src.backtest.walk_forward_report"
_WEEK = "2026-W51"
_SYMBOLS = ["AAA", "BBB", "CCC"]
_AAA_ROW = {
    "total_return": 0.02,
    "sharpe_ratio": 1.0,
    "market": "us",
    "symbol": "AAA",
    "fold_count": 2,
}
_BBB_ERROR_ROW = {"market": "us", "symbol": "BBB", "error": "Connection Error: 一時の失敗"}


class _Killed(BaseException):
    """デプロイの起き直しでプロセスが消えたことの代わり。except Exception では捕まらない"""


def _run(
    report_dir: Path,
    symbols: list[str] | None = None,
    fail_at: str | None = None,
    kill_at: str | None = None,
) -> tuple[list[str], dict]:
    """1回分を回し、run_backtest_walk_forward が呼ばれた銘柄と結果を返す。"""
    called: list[str] = []

    def _fake_wf(**kwargs):
        symbol = kwargs["symbol"]
        if symbol == kill_at:
            raise _Killed()
        called.append(symbol)
        if symbol == fail_at:
            raise RuntimeError("まだ落ちる")
        return None, None, pd.DataFrame({"total_return": [0.04, 0.06], "sharpe_ratio": [1.0, 1.0]})

    tasks = [SymbolTask(market="us", symbol=s) for s in symbols or _SYMBOLS]
    result: dict = {}
    with (
        patch(f"{_MOD}.run_backtest_walk_forward", side_effect=_fake_wf),
        patch(f"{_MOD}.get_results_dir", return_value=str(report_dir.parent)),
        patch(f"{_MOD}.ensure_dir", return_value=str(report_dir)),
        patch(f"{_MOD}.save_experiment_run"),
        patch(f"{_MOD}.week_key_at", return_value=_WEEK),
    ):
        try:
            result = run_walk_forward_comparison_report(tasks)
        except _Killed:
            pass
    return called, result


def _partial_rows(report_dir: Path, symbol: str) -> list[dict]:
    lines = partial_path(report_dir, _WEEK).read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, lines) if r.get("symbol") == symbol]


@pytest.fixture
def report_dir(tmp_path: Path) -> Path:
    """成功の AAA と失敗の BBB まで進んで消えた回の途中のファイルを置く。"""
    path = tmp_path / "walk_forward_reports"
    path.mkdir()
    start_partial(partial_path(path, _WEEK), dict(WEEKLY_JOB_PARAMS), [_AAA_ROW, _BBB_ERROR_ROW])
    return path


def test_resumed_run_retries_error_symbol_and_replaces_its_row(report_dir):
    called, result = _run(report_dir)

    # 成功の AAA は呼ばず、失敗の BBB と残りの CCC だけを回す
    assert called == ["BBB", "CCC"]
    df = pd.read_csv(result["summary_path"])
    assert sorted(df["symbol"]) == _SYMBOLS
    assert "error" not in df.columns
    returns = dict(zip(df["symbol"], df["total_return"]))
    assert returns == pytest.approx({"AAA": 0.02, "BBB": 0.05, "CCC": 0.05})
    assert (result["success"], result["failed"], result["total"]) == (3, 0, 3)
    assert result["failed_symbols"] == []
    # 引き継いだのは成功の AAA だけ
    assert result["resumed"] == 1
    assert "失敗した銘柄" not in Path(result["markdown_path"]).read_text(encoding="utf-8")
    # 途中のファイルにも BBB は成功の1行だけが残る
    rows = _partial_rows(report_dir, "BBB")
    assert len(rows) == 1
    assert "error" not in rows[0]


def test_symbol_failing_again_keeps_single_error_row(report_dir):
    called, result = _run(report_dir, fail_at="BBB")

    assert called == ["BBB", "CCC"]
    df = pd.read_csv(result["summary_path"])
    assert sorted(df["symbol"]) == _SYMBOLS
    assert df.loc[df["symbol"] == "BBB", "error"].tolist() == ["まだ落ちる"]
    assert (result["success"], result["failed"], result["total"]) == (2, 1, 3)
    assert result["failed_symbols"] == ["us/BBB: まだ落ちる"]
    assert [r["error"] for r in _partial_rows(report_dir, "BBB")] == ["まだ落ちる"]

    # 全部済んだ印のある週は、失敗の銘柄があっても回さない
    called, again = _run(report_dir)
    assert called == []
    assert again == result


def test_retry_run_killed_midway_still_retries_next_time(report_dir):
    called, _ = _run(report_dir, kill_at="BBB")
    assert called == []

    called, result = _run(report_dir)

    assert called == ["BBB", "CCC"]
    assert result["failed"] == 0


def test_error_row_outside_targets_is_kept_in_partial_file(report_dir):
    called, _ = _run(report_dir, symbols=["AAA", "CCC"])

    assert called == ["CCC"]
    assert _partial_rows(report_dir, "BBB") == [_BBB_ERROR_ROW]
