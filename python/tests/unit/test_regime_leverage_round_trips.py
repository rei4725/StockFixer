"""regime_leverage_log の1往復ごとの表（#2222）のテスト。DB には触らない。"""

import logging
import sys
from datetime import datetime
from typing import Optional

import pandas as pd
import pytest
import run_regime_leverage_trend

from src.reporting.regime_leverage_round_trips import build_regime_leverage_round_trips
from src.reporting.regime_leverage_trend import format_regime_leverage_trend_markdown
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot

_TRADE_COLUMNS = [
    "entry_date",
    "exit_date",
    "exit_reason",
    "equity_at_entry_jpy",
    "equity_after_exit_jpy",
    "return_rate",
    "holding_days",
]


def _row(
    row_id: int,
    executed_at: datetime,
    action: str,
    reason: str,
    equity_now: float,
    equity_at_entry: Optional[float] = None,
) -> RegimeLeverageSnapshot:
    return RegimeLeverageSnapshot(
        id=row_id,
        executed_at=executed_at,
        action=action,
        reason=reason,
        spy_price_usd=600.0,
        usdjpy_rate=150.0,
        shares=16.0 if action == "entry" else 0.0,
        entry_date=executed_at if action == "entry" else None,
        entry_price_jpy=None,
        entry_commission_jpy=None,
        equity_at_entry_jpy=equity_at_entry,
        stop_price_jpy=None,
        equity_now_jpy=equity_now,
        maintenance_ratio=None,
    )


def _three_round_trips() -> list[RegimeLeverageSnapshot]:
    # executed_at は UTC。22:30 UTC は日本時間の翌日 07:30
    return [
        # 1往復目: 日本時間 11-03 に建て、11-10 に損切り（1,000,000 → 900,000 で -10%、7日）
        _row(1, datetime(2026, 11, 2, 22, 30), "entry", "regime_entry", 999_000.0, 1_000_000.0),
        _row(2, datetime(2026, 11, 5, 22, 30), "noop", "daily_noop", 950_000.0, 1_000_000.0),
        _row(3, datetime(2026, 11, 9, 22, 30), "exit", "initial_stop", 900_000.0),
        _row(4, datetime(2026, 11, 16, 22, 30), "noop", "weekly_noop", 900_000.0),
        # 2往復目: 日本時間 11-24 に建て、12-08 に転換で決済（900,000 → 990,000 で +10%、14日）
        _row(5, datetime(2026, 11, 23, 22, 30), "entry", "regime_entry", 899_000.0, 900_000.0),
        _row(6, datetime(2026, 12, 7, 22, 30), "exit", "regime_flip", 990_000.0),
        # 3往復目: 日本時間 12-15 に建て、決済の前で終わる
        _row(7, datetime(2026, 12, 14, 22, 30), "entry", "regime_entry", 989_000.0, 990_000.0),
        _row(8, datetime(2026, 12, 15, 22, 30), "noop", "daily_noop", 1_000_000.0, 990_000.0),
    ]  # fmt: skip


def test_round_trips_match_hand_calculation():
    rows = _three_round_trips()
    df = build_regime_leverage_round_trips(list(reversed(rows)))

    assert list(df.columns) == _TRADE_COLUMNS
    assert len(df) == 3

    stop = df.iloc[0]
    assert stop["entry_date"] == "2026-11-03"
    assert stop["exit_date"] == "2026-11-10"
    assert stop["exit_reason"] == "initial_stop"
    assert stop["equity_at_entry_jpy"] == pytest.approx(1_000_000.0)
    assert stop["equity_after_exit_jpy"] == pytest.approx(900_000.0)
    assert stop["return_rate"] == pytest.approx(900_000.0 / 1_000_000.0 - 1.0)
    assert stop["holding_days"] == 7

    flip = df.iloc[1]
    assert flip["entry_date"] == "2026-11-24"
    assert flip["exit_date"] == "2026-12-08"
    assert flip["exit_reason"] == "regime_flip"
    assert flip["return_rate"] == pytest.approx(990_000.0 / 900_000.0 - 1.0)
    assert flip["holding_days"] == 14

    still_open = df.iloc[2]
    assert still_open["entry_date"] == "2026-12-15"
    assert still_open["equity_at_entry_jpy"] == pytest.approx(990_000.0)
    for column in ("exit_date", "exit_reason", "equity_after_exit_jpy", "return_rate"):
        assert pd.isna(still_open[column])
    assert pd.isna(still_open["holding_days"])


def test_round_trips_skip_exit_without_entry_with_warning(caplog):
    rows = [
        _row(1, datetime(2026, 11, 2, 22, 30), "exit", "margin_call", 800_000.0),
        _row(2, datetime(2026, 11, 9, 22, 30), "entry", "regime_entry", 799_000.0, 800_000.0),
        _row(3, datetime(2026, 11, 10, 22, 30), "exit", "margin_call", 720_000.0),
    ]
    with caplog.at_level(logging.WARNING):
        df = build_regime_leverage_round_trips(rows)

    assert len(df) == 1
    assert df.iloc[0]["exit_reason"] == "margin_call"
    assert df.iloc[0]["return_rate"] == pytest.approx(-0.1)
    assert df.iloc[0]["holding_days"] == 1
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "id=1" in warnings[0].getMessage()


def test_round_trips_entry_falls_back_to_equity_now_when_entry_equity_missing():
    rows = [
        _row(1, datetime(2026, 11, 2, 22, 30), "entry", "regime_entry", 500_000.0, None),
        _row(2, datetime(2026, 11, 3, 22, 30), "exit", "regime_flip", 550_000.0),
    ]
    df = build_regime_leverage_round_trips(rows)

    assert df.iloc[0]["equity_at_entry_jpy"] == pytest.approx(500_000.0)
    assert df.iloc[0]["return_rate"] == pytest.approx(0.1)


def test_round_trips_with_no_rows_is_empty_with_columns():
    df = build_regime_leverage_round_trips([])

    assert df.empty
    assert list(df.columns) == _TRADE_COLUMNS
    assert format_regime_leverage_trend_markdown(df) == "データなし"


def test_cli_trades_flag_outputs_round_trips(monkeypatch, capsys):
    monkeypatch.setattr(
        run_regime_leverage_trend,
        "load_regime_leverage_log",
        lambda since=None: _three_round_trips(),
    )
    monkeypatch.setattr(
        sys, "argv", ["run_regime_leverage_trend.py", "--trades", "--format", "csv"]
    )
    run_regime_leverage_trend.main()
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == ",".join(_TRADE_COLUMNS)
    assert lines[1].startswith("2026-11-03,2026-11-10,initial_stop,")
    assert len(lines) == 4
