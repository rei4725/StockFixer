"""reporting/optimize_history_trend の回ごとの最良の行の表のテスト（#2290）。期待値は手で決めた値。"""

import io
import math
from unittest.mock import patch

import pandas as pd
import pytest

from src.backtest.optimizer.persistence import _sort_best_first
from src.reporting import optimize_history_trend as oht
from src.reporting.optimize_history_trend import (
    COLUMNS,
    build_optimize_history_trend,
    format_optimize_history_trend_csv,
    format_optimize_history_trend_markdown,
    load_optimize_history_trend,
    load_optimize_runs,
)

_HEADER = (
    "total_return,sharpe_ratio,num_trades,threshold,stop_loss_pct,take_profit_pct,"
    "position_sizing,pbo,error\n"
)
# jp_7203 の1回目: error の行（sharpe 9.9）を除くと threshold 1.0 が最良
_JP_RUN1 = _HEADER + (
    "0.05,1.0,10,0.5,0.03,0.06,fixed,0.2,\n"
    "0.10,2.0,12,1.0,0.05,0.10,fixed,0.3,\n"
    "0.90,9.9,1,1.5,0.05,0.10,fixed,0.1,no trades\n"
)
# jp_7203 の2回目: threshold 0.5 が最良（1回目から変わった）
_JP_RUN2 = _HEADER + (
    "0.20,3.0,15,0.5,0.04,0.08,fixed,0.25,\n" "0.01,1.0,8,1.0,0.05,0.10,fixed,0.4,\n"
)
# us_AAPL は2回とも threshold 0.5 が最良（変わらない）
_US_RUN1 = _HEADER + (
    "0.07,1.5,9,0.5,0.02,0.04,fixed,0.5,\n" "0.02,0.5,5,1.0,0.02,0.04,fixed,0.6,\n"
)
_US_RUN2 = _HEADER + (
    "0.08,2.0,11,0.5,0.03,0.05,fixed,0.35,\n" "-0.05,-1.0,4,1.0,0.03,0.05,fixed,0.7,\n"
)


@pytest.fixture
def optimize_dir(tmp_path):
    jp = tmp_path / "jp_7203"
    us = tmp_path / "us_AAPL"
    jp.mkdir()
    us.mkdir()
    (jp / "optimize_20261124_221856.csv").write_text(_JP_RUN2, encoding="utf-8")
    (jp / "optimize_20261117_233858.csv").write_text(_JP_RUN1, encoding="utf-8")
    (us / "optimize_20261117_230000.csv").write_text(_US_RUN1, encoding="utf-8")
    (us / "optimize_20261124_220000.csv").write_text(_US_RUN2, encoding="utf-8-sig")
    # 読めないファイル（空）は警告して飛ばす
    (us / "optimize_20261201_000000.csv").write_text("", encoding="utf-8")
    # 形の違う名前・置き場は読まない
    (us / "summary_20261124_220000.csv").write_text(_US_RUN2, encoding="utf-8")
    (tmp_path / "nounderscore").mkdir()
    (tmp_path / "jp_9999.csv").write_text(_US_RUN2, encoding="utf-8")
    return tmp_path


def _row(df: pd.DataFrame, symbol: str, run: str) -> pd.Series:
    hit = df[(df["symbol"] == symbol) & (df["run"] == run)]
    assert len(hit) == 1
    return hit.iloc[0]


def test_load_skips_unreadable_with_warning(optimize_dir):
    with patch.object(oht.logger, "warning") as mock_warning:
        runs = load_optimize_runs(str(optimize_dir))
    assert [(m, s, r) for m, s, r, _ in runs] == [
        ("jp", "7203", "20261117_233858"),
        ("jp", "7203", "20261124_221856"),
        ("us", "AAPL", "20261117_230000"),
        ("us", "AAPL", "20261124_220000"),
    ]
    assert mock_warning.call_count == 1
    assert "optimize_20261201_000000.csv" in str(mock_warning.call_args)


def test_best_row_excludes_error_and_threshold_changed(optimize_dir):
    df = load_optimize_history_trend(str(optimize_dir))
    assert tuple(df.columns) == COLUMNS
    assert len(df) == 4

    jp1 = _row(df, "7203", "20261117_233858")
    assert jp1["n_candidates"] == 3
    assert jp1["n_errors"] == 1
    assert jp1["threshold"] == pytest.approx(1.0)
    assert jp1["sharpe_ratio"] == pytest.approx(2.0)
    assert jp1["stop_loss_pct"] == pytest.approx(0.05)
    assert jp1["take_profit_pct"] == pytest.approx(0.10)
    assert jp1["total_return"] == pytest.approx(0.10)
    assert jp1["num_trades"] == 12
    assert jp1["pbo"] == pytest.approx(0.3)
    assert jp1["threshold_changed"] is None

    jp2 = _row(df, "7203", "20261124_221856")
    assert jp2["threshold"] == pytest.approx(0.5)
    assert jp2["n_errors"] == 0
    assert jp2["threshold_changed"] is True

    us1 = _row(df, "AAPL", "20261117_230000")
    assert us1["threshold"] == pytest.approx(0.5)
    assert us1["threshold_changed"] is None
    us2 = _row(df, "AAPL", "20261124_220000")
    assert us2["threshold"] == pytest.approx(0.5)
    assert us2["sharpe_ratio"] == pytest.approx(2.0)
    assert us2["threshold_changed"] is False


def test_order_matches_persistence_sort_best_first():
    df = pd.read_csv(io.StringIO(_JP_RUN1))
    valid = df[df["error"].isna()]
    for sort_by in ("sharpe_ratio", "total_return", "num_trades", "pbo"):
        expected = _sort_best_first(valid, sort_by).iloc[0]
        got = build_optimize_history_trend([("jp", "7203", "r1", df)], sort_by=sort_by)
        assert got.iloc[0]["threshold"] == pytest.approx(expected["threshold"])

    cost = pd.DataFrame(
        {"threshold": [0.5, 1.0], "cost_impact_return": [0.02, 0.01], "error": [None, None]}
    )
    expected = _sort_best_first(cost, "cost_impact_return").iloc[0]
    got = build_optimize_history_trend([("jp", "7203", "r1", cost)], sort_by="cost_impact_return")
    assert got.iloc[0]["threshold"] == pytest.approx(expected["threshold"]) == 1.0


def test_all_error_run_is_null_and_not_used_as_previous():
    ok1 = pd.DataFrame({"threshold": [0.5], "sharpe_ratio": [1.0], "error": [None]})
    bad = pd.DataFrame({"threshold": [1.0], "sharpe_ratio": [5.0], "error": ["boom"]})
    ok2 = pd.DataFrame({"threshold": [0.5], "sharpe_ratio": [1.2], "error": [None]})
    df = build_optimize_history_trend(
        [("us", "X", "r1", ok1), ("us", "X", "r2", bad), ("us", "X", "r3", ok2)]
    )
    assert math.isnan(df.iloc[1]["threshold"])
    assert math.isnan(df.iloc[1]["pbo"])
    assert df.iloc[1]["threshold_changed"] is None
    assert df.iloc[2]["threshold_changed"] is False


def test_missing_dir_returns_empty(tmp_path):
    df = load_optimize_history_trend(str(tmp_path / "nothing"))
    assert df.empty
    assert tuple(df.columns) == COLUMNS
    assert format_optimize_history_trend_markdown(df) == "データなし"


def test_markdown_and_csv(optimize_dir):
    df = load_optimize_history_trend(str(optimize_dir))
    md = format_optimize_history_trend_markdown(df).splitlines()
    assert md[0] == "| " + " | ".join(COLUMNS) + " |"
    assert len(md) == 2 + 4
    assert md[2].startswith("| jp | 7203 | 20261117_233858 | 3 | 1 | 1 |")
    assert md[2].endswith("| null |")
    assert md[3].endswith("| True |")

    csv_lines = format_optimize_history_trend_csv(df).splitlines()
    assert csv_lines[0] == ",".join(COLUMNS)
    assert csv_lines[1].endswith(",null")
    assert csv_lines[4].endswith(",False")
