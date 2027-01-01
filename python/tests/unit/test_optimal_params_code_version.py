"""最適パラメータの行に計算したコードの版を残し、版の違う銘柄を飛ばさず先に計算する（#3941）。"""

import json
import tempfile
from datetime import datetime, timedelta
from unittest.mock import patch

import pandas as pd
import pytest
from tests.unit.optimal_params_isolation import redirect_optimal_params

from src.domain.types import SymbolTask

_GET = "src.backtest.optimizer.batch.get_optimal_params"
_RUN = "src.backtest.optimizer.batch.run_optimization"
_SAVE_CSV = "src.backtest.optimizer.batch.save_optimization_results"
_SAVE_JSON = "src.backtest.optimizer.batch.save_optimal_params_json"
_FEATURES = "src.backtest.optimizer.batch.load_stock_features"
_VERSION = "src.backtest.optimizer.batch.optimize_code_version"
_NOW_VERSION = "aaaaaaaaaaaa"


def _result_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "threshold": [0.004, 0.006],
            "sharpe_ratio": [1.5, 1.2],
            "win_rate": [0.6, 0.55],
            "avg_win": [0.03, 0.02],
            "avg_loss": [0.01, 0.015],
            "num_trades": [50, 45],
        }
    )


def test_saved_row_has_code_version():
    from src.backtest.optimizer import save_optimal_params_json
    from src.backtest.optimizer.code_version import optimize_code_version

    with tempfile.TemporaryDirectory() as root, redirect_optimal_params(root):
        path = save_optimal_params_json(_result_df(), "jp", "7203")
        with open(path, "r", encoding="utf-8") as f:
            saved = json.load(f)

    assert saved["jp_7203"]["code_version"] == optimize_code_version()
    assert saved["jp_7203"]["code_version"] != "unknown"


def test_order_side_reads_rows_with_code_version():
    """発注の側は知らない欄 code_version で落ちず、閾値と Kelly の入力を今までどおり読む。"""
    from src.backtest.optimizer import save_optimal_params_json
    from src.trading.execution import params

    with tempfile.TemporaryDirectory() as root, redirect_optimal_params(root):
        save_optimal_params_json(_result_df(), "jp", "7203")
        threshold, readable = params._base_threshold_with_readable("jp", "7203")
        kelly = params._resolve_kelly_params("jp", "7203")

    assert readable is True
    assert threshold == pytest.approx(params.floor_base_threshold(0.004, params.BUY_THRESHOLD))
    assert kelly == (pytest.approx(0.6), pytest.approx(0.03), pytest.approx(0.01))


def test_code_version_scope_excludes_record_and_write_only_files():
    """版の範囲は計算の .py だけで、書き出し・記録・順と飛ばしの .py を入れない。"""
    from src.backtest.optimizer.code_version import _PYTHON_DIR, OPTIMIZE_CODE_SCOPE

    for rel in OPTIMIZE_CODE_SCOPE:
        assert (_PYTHON_DIR / rel).is_file(), rel
    for rel in (
        "src/backtest/optimizer/persistence.py",
        "src/backtest/optimizer/batch.py",
        "src/backtest/optimizer/code_version.py",
        "src/backtest/metrics/reporting.py",
        "src/backtest/pipeline/reporting.py",
        "src/orchestration/jobs/optimize_run_record.py",
    ):
        assert rel not in OPTIMIZE_CODE_SCOPE
    for rel in (
        "src/backtest/optimizer/grid.py",
        "src/backtest/signal_generator.py",
        "src/backtest/backtester.py",
        "src/backtest/execution.py",
        "src/backtest/slippage.py",
    ):
        assert rel in OPTIMIZE_CODE_SCOPE


def _row(days_ago: float, version: str | None) -> dict:
    row = {"timestamp": (datetime.now() - timedelta(days=days_ago)).isoformat()}
    if version is not None:
        row["code_version"] = version
    return row


@pytest.fixture
def batch_mocks():
    with (
        patch(_VERSION, return_value=_NOW_VERSION),
        patch(_FEATURES, return_value=pd.DataFrame({"y": [0.01]})),
        patch(_RUN, return_value=_result_df()) as run,
        patch(_SAVE_CSV, return_value="/tmp/r.csv"),
        patch(_SAVE_JSON, return_value="/tmp/p.json"),
        patch(_GET) as get,
    ):
        yield run, get


def test_recent_symbol_with_same_version_is_skipped_but_other_versions_run(batch_mocks):
    from src.backtest.optimizer import run_optimize_batch

    run, get = batch_mocks
    rows = {
        "SAME": _row(1, _NOW_VERSION),
        "OLDVER": _row(1, "bbbbbbbbbbbb"),
        "NOVER": _row(1, None),
    }
    get.side_effect = lambda market, symbol: rows[symbol]

    results = run_optimize_batch(
        [SymbolTask(market="jp", symbol=s) for s in rows],
        max_workers=1,
        skip_days=6,
    )

    by_symbol = {r["symbol"]: r for r in results}
    assert by_symbol["SAME"]["status"] == "skipped"
    assert by_symbol["SAME"]["reason"] == "recent"
    assert by_symbol["OLDVER"]["status"] == "success"
    assert by_symbol["NOVER"]["status"] == "success"
    assert sorted(c.kwargs["symbol"] for c in run.call_args_list) == ["NOVER", "OLDVER"]


def test_unknown_current_version_keeps_timestamp_only_skip(batch_mocks):
    """今の版を測れない日は、全銘柄を計算し直さず、今までどおり日時だけで飛ばす。"""
    from src.backtest.optimizer import run_optimize_batch

    run, get = batch_mocks
    get.side_effect = lambda market, symbol: _row(1, "bbbbbbbbbbbb")
    with patch(_VERSION, return_value="unknown"):
        results = run_optimize_batch(
            [SymbolTask(market="jp", symbol="7203")], max_workers=1, skip_days=6
        )

    assert results[0]["reason"] == "recent"
    run.assert_not_called()


def test_other_version_symbols_are_computed_first(batch_mocks):
    from src.backtest.optimizer import run_optimize_batch

    run, get = batch_mocks
    # 版が同じで日の古い銘柄より、版の違う・版の無い新しい銘柄を先にする
    rows = {
        "SAME_OLD": _row(30, _NOW_VERSION),
        "OLDVER_NEW": _row(10, "bbbbbbbbbbbb"),
        "NOVER_NEW": _row(9, None),
        "SAME_NEW": _row(8, _NOW_VERSION),
    }
    get.side_effect = lambda market, symbol: rows[symbol]

    run_optimize_batch(
        [SymbolTask(market="us", symbol=s) for s in rows],
        max_workers=1,
        skip_days=6,
    )

    computed = [c.kwargs["symbol"] for c in run.call_args_list]
    assert computed == ["OLDVER_NEW", "NOVER_NEW", "SAME_OLD", "SAME_NEW"]


def test_backlog_counts_other_version_symbols(batch_mocks):
    from src.backtest.optimizer.batch import count_optimization_backlog

    _, get = batch_mocks
    rows = {"SAME": _row(1, _NOW_VERSION), "OLDVER": _row(1, "bbbbbbbbbbbb")}
    get.side_effect = lambda market, symbol: rows[symbol]

    remaining, _ = count_optimization_backlog(
        [{"market": "jp", "symbol": s} for s in rows], skip_days=6
    )

    assert remaining == 1


def test_code_version_counts_by_version(batch_mocks):
    from src.backtest.optimizer.batch import count_code_versions

    _, get = batch_mocks
    rows = {
        "A": _row(1, _NOW_VERSION),
        "B": _row(1, _NOW_VERSION),
        "C": _row(1, "bbbbbbbbbbbb"),
        "D": _row(1, None),
        "E": None,
    }
    get.side_effect = lambda market, symbol: rows[symbol]

    tasks = [{"market": "jp", "symbol": s} for s in rows]
    # market の無い行は行を引けないので missing に数え、例外を出さない
    counts = count_code_versions(tasks + [{"symbol": "NOMARKET"}])

    assert counts == {
        "bbbbbbbbbbbb": 1,
        "missing": 2,
        "unrecorded": 1,
        _NOW_VERSION: 2,
    }
