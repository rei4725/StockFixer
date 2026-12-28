"""紙のレジームレバレッジ戦略の期間を通した成績の1行の表（#3095）のテスト。DB には触らない。"""

import sys
from datetime import datetime
from typing import Optional

import pandas as pd
import pytest
import run_regime_leverage_trend

from src.reporting.regime_leverage_round_trips import build_regime_leverage_round_trips
from src.reporting.regime_leverage_trend import (
    build_regime_leverage_equity_series,
    build_regime_leverage_summary,
)
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot

_SUMMARY_COLUMNS = [
    "first_date",
    "last_date",
    "days",
    "equity_first_jpy",
    "equity_last_jpy",
    "total_return",
    "max_drawdown",
    "annualized_return",
    "calmar",
    "round_trips",
    "closed_trips",
    "wins",
    "peak_date",
    "current_drawdown",
]


def _row(
    row_id: int,
    executed_at: datetime,
    action: str,
    reason: str,
    equity_now: float,
    equity_at_entry: Optional[float],
) -> RegimeLeverageSnapshot:
    return RegimeLeverageSnapshot(
        id=row_id,
        executed_at=executed_at,
        action=action,
        reason=reason,
        spy_price_usd=600.0,
        usdjpy_rate=150.0,
        shares=16.0,
        entry_date=None,
        entry_price_jpy=None,
        entry_commission_jpy=None,
        equity_at_entry_jpy=equity_at_entry,
        stop_price_jpy=None,
        equity_now_jpy=equity_now,
        maintenance_ratio=None,
    )


def _rows() -> list[RegimeLeverageSnapshot]:
    """2往復（勝ち +5%・負け -10%）と未決済1つ。日本時間 11-03 から 11-09 の7日。"""
    return [
        _row(1, datetime(2026, 11, 2, 23, 0), "entry", "regime_entry", 1_000_000.0, 1_000_000.0),
        _row(2, datetime(2026, 11, 3, 22, 30), "noop", "daily_noop", 1_100_000.0, 1_000_000.0),
        _row(3, datetime(2026, 11, 4, 22, 30), "exit", "regime_exit", 1_050_000.0, 1_000_000.0),
        _row(4, datetime(2026, 11, 5, 23, 0), "entry", "regime_entry", 1_050_000.0, 1_050_000.0),
        _row(5, datetime(2026, 11, 6, 22, 30), "exit", "stop_loss", 945_000.0, 1_050_000.0),
        _row(6, datetime(2026, 11, 7, 23, 0), "entry", "regime_entry", 945_000.0, 945_000.0),
        _row(7, datetime(2026, 11, 8, 22, 30), "noop", "daily_noop", 990_000.0, 945_000.0),
    ]  # fmt: skip


# 手で計算した値: 最高値 1,100,000 から 945,000 まで落ちる。始め 1,000,000、終わり 990,000
_EXPECTED_MAX_DRAWDOWN = 1 - 945_000.0 / 1_100_000.0
_EXPECTED_TOTAL_RETURN = 990_000.0 / 1_000_000.0 - 1


def test_summary_counts_trips_and_takes_computed_values():
    rows = _rows()
    equity = build_regime_leverage_equity_series(rows)
    trips = build_regime_leverage_round_trips(rows)

    df = build_regime_leverage_summary(
        equity, trips, max_drawdown=0.14, annualized_return=-0.3, calmar=None
    )

    # 末尾に指数の4列が続く（#3695）。既存の列の並びは先頭で確かめる
    assert list(df.columns)[: len(_SUMMARY_COLUMNS)] == _SUMMARY_COLUMNS
    assert len(df) == 1
    row = df.iloc[0]
    assert row["first_date"] == "2026-11-03"
    assert row["last_date"] == "2026-11-09"
    assert row["days"] == 7
    assert row["equity_first_jpy"] == pytest.approx(1_000_000.0)
    assert row["equity_last_jpy"] == pytest.approx(990_000.0)
    assert row["total_return"] == pytest.approx(_EXPECTED_TOTAL_RETURN)
    assert row["max_drawdown"] == pytest.approx(0.14)
    assert row["annualized_return"] == pytest.approx(-0.3)
    assert row["calmar"] is None
    assert row["round_trips"] == 3
    assert row["closed_trips"] == 2
    assert row["wins"] == 1


def test_summary_reports_peak_date_and_current_drawdown():
    rows = _rows()
    equity = build_regime_leverage_equity_series(rows)
    trips = build_regime_leverage_round_trips(rows)

    df = build_regime_leverage_summary(
        equity, trips, max_drawdown=0.14, annualized_return=-0.3, calmar=None
    )

    row = df.iloc[0]
    assert row["peak_date"] == "2026-11-04"
    assert row["current_drawdown"] == pytest.approx(1 - 990_000.0 / 1_100_000.0)


def test_summary_current_drawdown_is_zero_when_last_day_is_peak():
    equity = pd.Series(
        [1_000_000.0, 1_100_000.0, 1_050_000.0, 1_100_000.0],
        index=pd.DatetimeIndex(
            pd.to_datetime(["2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06"])
        ),
    )
    trips = build_regime_leverage_round_trips([])

    df = build_regime_leverage_summary(
        equity, trips, max_drawdown=None, annualized_return=None, calmar=None
    )

    row = df.iloc[0]
    assert row["peak_date"] == "2026-11-06"
    assert row["current_drawdown"] == pytest.approx(0.0)


def test_summary_with_no_rows_is_empty_with_columns():
    equity = build_regime_leverage_equity_series([])
    trips = build_regime_leverage_round_trips([])

    df = build_regime_leverage_summary(
        equity, trips, max_drawdown=None, annualized_return=None, calmar=None
    )

    assert df.empty
    assert list(df.columns)[: len(_SUMMARY_COLUMNS)] == _SUMMARY_COLUMNS
    assert df.to_csv(index=False).strip().startswith(",".join(_SUMMARY_COLUMNS) + ",")


def test_cli_summary_computes_drawdown_from_equity_series(monkeypatch, capsys):
    monkeypatch.setattr(
        run_regime_leverage_trend, "load_regime_leverage_log", lambda since=None: _rows()
    )
    monkeypatch.setattr(
        sys, "argv", ["run_regime_leverage_trend.py", "--summary", "--format", "csv"]
    )
    run_regime_leverage_trend.main()
    out = capsys.readouterr().out

    lines = out.splitlines()
    assert lines[0].startswith(",".join(_SUMMARY_COLUMNS) + ",")
    assert len(lines) == 2
    values = dict(zip(_SUMMARY_COLUMNS, lines[1].split(",")))
    assert float(values["max_drawdown"]) == pytest.approx(_EXPECTED_MAX_DRAWDOWN)
    assert float(values["total_return"]) == pytest.approx(_EXPECTED_TOTAL_RETURN)
    assert float(values["annualized_return"]) == pytest.approx(0.99 ** (252 / 6) - 1)
    # 日々の騰落が 6 しか無く MIN_CALMAR_DAYS に届かないので Calmar は空
    assert values["calmar"] == ""
    assert (values["round_trips"], values["closed_trips"], values["wins"]) == ("3", "2", "1")


def test_cli_without_summary_keeps_daily_and_trades_tables(monkeypatch, capsys):
    rows = _rows()
    monkeypatch.setattr(
        run_regime_leverage_trend, "load_regime_leverage_log", lambda since=None: rows
    )

    monkeypatch.setattr(sys, "argv", ["run_regime_leverage_trend.py", "--format", "csv"])
    run_regime_leverage_trend.main()
    assert capsys.readouterr().out.splitlines()[0].startswith("date,rows,action,")

    monkeypatch.setattr(
        sys, "argv", ["run_regime_leverage_trend.py", "--trades", "--format", "csv"]
    )
    run_regime_leverage_trend.main()
    expected = build_regime_leverage_round_trips(rows).to_csv(index=False)
    assert capsys.readouterr().out == expected
    assert len(expected.splitlines()) == 4
