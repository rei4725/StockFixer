"""紙のレジームレバレッジの往復ごとの最大の含み損と損切りの線までの最小の余地（#3390）のテスト。

DB には触らない。
"""

import sys
from datetime import datetime
from typing import Optional

import pandas as pd
import pytest
import run_regime_leverage_trend

from src.reporting.regime_leverage_trend import format_regime_leverage_trend_markdown
from src.reporting.regime_leverage_trip_excursions import (
    build_regime_leverage_trip_excursions,
)
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot

_EXCURSION_COLUMNS = [
    "entry_date",
    "exit_date",
    "exit_reason",
    "equity_at_entry_jpy",
    "worst_change",
    "worst_date",
    "best_change",
    "min_stop_cushion",
    "min_stop_cushion_date",
    "min_maintenance_ratio",
    "min_maintenance_ratio_date",
]


def _row(
    row_id: int,
    executed_at: datetime,
    action: str,
    reason: str,
    equity_now: float,
    equity_at_entry: Optional[float] = None,
    spy: Optional[float] = None,
    stop: Optional[float] = None,
    maintenance: Optional[float] = None,
) -> RegimeLeverageSnapshot:
    return RegimeLeverageSnapshot(
        id=row_id,
        executed_at=executed_at,
        action=action,
        reason=reason,
        spy_price_usd=spy,  # type: ignore[arg-type]
        usdjpy_rate=150.0,
        shares=16.0 if equity_at_entry is not None else 0.0,
        entry_date=None,
        entry_price_jpy=None,
        entry_commission_jpy=None,
        equity_at_entry_jpy=equity_at_entry,
        stop_price_jpy=stop,
        equity_now_jpy=equity_now,
        maintenance_ratio=maintenance,
    )


def _two_trips() -> list[RegimeLeverageSnapshot]:
    # executed_at は UTC。22:30 UTC は日本時間の翌日 07:30
    return [
        # 建てる前の行は往復に入らない
        _row(1, datetime(2026, 11, 1, 22, 30), "noop", "weekly_noop", 1_000_000.0, spy=500.0),
        # 1往復目: 日本時間 11-03 に建て、11-10 に損切り
        _row(2, datetime(2026, 11, 2, 22, 30), "entry", "regime_entry", 999_000.0,
             1_000_000.0, spy=600.0, stop=81_000.0),
        _row(3, datetime(2026, 11, 5, 22, 30), "noop", "daily_noop", 950_000.0,
             1_000_000.0, spy=570.0, stop=81_000.0),
        # stop の値の無い行: 余地は飛ばし、評価額は使う
        _row(4, datetime(2026, 11, 6, 22, 30), "noop", "daily_noop", 1_020_000.0,
             1_000_000.0, spy=610.0, stop=None),
        _row(5, datetime(2026, 11, 9, 22, 30), "exit", "initial_stop", 900_000.0,
             None, spy=535.0, stop=81_000.0),
        # 建玉の無い間の行は往復に入らない
        _row(6, datetime(2026, 11, 16, 22, 30), "noop", "weekly_noop", 800_000.0, spy=400.0),
        # 2往復目: 日本時間 11-24 に建て、決済の前で終わる。stop の値が全部無い
        _row(7, datetime(2026, 11, 23, 22, 30), "entry", "regime_entry", 899_000.0,
             900_000.0, spy=None, stop=None),
        _row(8, datetime(2026, 11, 24, 22, 30), "noop", "daily_noop", 945_000.0,
             900_000.0, spy=620.0, stop=None),
    ]  # fmt: skip


def test_trip_excursions_match_hand_calculation():
    df = build_regime_leverage_trip_excursions(list(reversed(_two_trips())))

    assert list(df.columns) == _EXCURSION_COLUMNS
    assert len(df) == 2

    stop = df.iloc[0]
    assert stop["entry_date"] == "2026-11-03"
    assert stop["exit_date"] == "2026-11-10"
    assert stop["exit_reason"] == "initial_stop"
    assert stop["equity_at_entry_jpy"] == pytest.approx(1_000_000.0)
    # 評価額の比: 999,000 → -0.001、950,000 → -0.05、1,020,000 → +0.02、決済の行 900,000 → -0.1
    assert stop["worst_change"] == pytest.approx(-0.1)
    assert stop["worst_date"] == "2026-11-10"
    assert stop["best_change"] == pytest.approx(0.02)
    # 余地: 600*150/81000-1 = 0.1111、570*150/81000-1 = 0.0556、行4は飛ばす、
    # 決済の行 535*150/81000-1 = -0.00926（損切りの線を割った）
    assert stop["min_stop_cushion"] == pytest.approx(535.0 * 150.0 / 81_000.0 - 1.0)
    assert stop["min_stop_cushion_date"] == "2026-11-10"

    still_open = df.iloc[1]
    assert still_open["entry_date"] == "2026-11-24"
    assert pd.isna(still_open["exit_date"])
    assert pd.isna(still_open["exit_reason"])
    assert still_open["equity_at_entry_jpy"] == pytest.approx(900_000.0)
    assert still_open["worst_change"] == pytest.approx(899_000.0 / 900_000.0 - 1.0)
    assert still_open["worst_date"] == "2026-11-24"
    assert still_open["best_change"] == pytest.approx(0.05)
    assert pd.isna(still_open["min_stop_cushion"])
    assert pd.isna(still_open["min_stop_cushion_date"])


def test_trip_excursions_entry_falls_back_to_equity_now():
    rows = [
        _row(1, datetime(2026, 11, 2, 22, 30), "entry", "regime_entry", 500_000.0,
             None, spy=600.0, stop=81_000.0),
        _row(2, datetime(2026, 11, 3, 22, 30), "exit", "regime_flip", 550_000.0,
             None, spy=610.0, stop=None),
    ]  # fmt: skip
    df = build_regime_leverage_trip_excursions(rows)

    assert df.iloc[0]["equity_at_entry_jpy"] == pytest.approx(500_000.0)
    assert df.iloc[0]["worst_change"] == pytest.approx(0.0)
    assert df.iloc[0]["worst_date"] == "2026-11-03"
    assert df.iloc[0]["best_change"] == pytest.approx(0.1)
    assert df.iloc[0]["min_stop_cushion"] == pytest.approx(600.0 * 150.0 / 81_000.0 - 1.0)


def test_trip_excursions_skip_exit_without_entry_and_close_on_next_entry():
    rows = [
        _row(1, datetime(2026, 11, 1, 22, 30), "exit", "margin_call", 800_000.0),
        _row(2, datetime(2026, 11, 2, 22, 30), "entry", "regime_entry", 790_000.0, 800_000.0),
        _row(3, datetime(2026, 11, 3, 22, 30), "entry", "regime_entry", 700_000.0, 700_000.0),
        _row(4, datetime(2026, 11, 4, 22, 30), "exit", "regime_flip", 770_000.0),
    ]  # fmt: skip
    df = build_regime_leverage_trip_excursions(rows)

    assert len(df) == 2
    assert pd.isna(df.iloc[0]["exit_date"])
    assert df.iloc[0]["worst_change"] == pytest.approx(790_000.0 / 800_000.0 - 1.0)
    assert df.iloc[1]["exit_reason"] == "regime_flip"
    assert df.iloc[1]["worst_change"] == pytest.approx(0.0)
    assert df.iloc[1]["best_change"] == pytest.approx(0.1)


def test_trip_excursions_with_no_rows_is_empty_with_columns():
    df = build_regime_leverage_trip_excursions([])

    assert df.empty
    assert list(df.columns) == _EXCURSION_COLUMNS
    assert format_regime_leverage_trend_markdown(df) == "データなし"


def test_cli_excursions_flag_outputs_trip_excursions(monkeypatch, capsys):
    monkeypatch.setattr(
        run_regime_leverage_trend,
        "load_regime_leverage_log",
        lambda since=None: _two_trips(),
    )
    monkeypatch.setattr(
        sys, "argv", ["run_regime_leverage_trend.py", "--excursions", "--format", "csv"]
    )
    run_regime_leverage_trend.main()
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == ",".join(_EXCURSION_COLUMNS)
    assert lines[1].startswith("2026-11-03,2026-11-10,initial_stop,")
    assert len(lines) == 3


def test_trip_excursions_min_maintenance_ratio_match_hand_calculation():
    rows = [
        # 1往復目: 値のある往復。建てた行と週次の行は None で飛ばし、最小 0.35 を最初に付けた日付
        _row(1, datetime(2026, 11, 2, 22, 30), "entry", "regime_entry", 999_000.0,
             1_000_000.0, spy=600.0, stop=81_000.0),
        _row(2, datetime(2026, 11, 3, 22, 30), "noop", "daily_noop", 980_000.0,
             1_000_000.0, spy=590.0, stop=81_000.0, maintenance=0.42),
        _row(3, datetime(2026, 11, 4, 22, 30), "noop", "daily_noop", 950_000.0,
             1_000_000.0, spy=570.0, stop=81_000.0, maintenance=0.35),
        _row(4, datetime(2026, 11, 5, 22, 30), "noop", "weekly_noop", 960_000.0,
             1_000_000.0, spy=575.0, stop=81_000.0),
        _row(5, datetime(2026, 11, 6, 22, 30), "noop", "daily_noop", 955_000.0,
             1_000_000.0, spy=572.0, stop=81_000.0, maintenance=0.35),
        _row(6, datetime(2026, 11, 9, 22, 30), "exit", "regime_flip", 990_000.0,
             None, spy=595.0, stop=None),
        # 2往復目: 維持率が全部 None
        _row(7, datetime(2026, 11, 16, 22, 30), "entry", "regime_entry", 990_000.0,
             990_000.0, spy=600.0, stop=81_000.0),
        _row(8, datetime(2026, 11, 17, 22, 30), "exit", "regime_flip", 1_000_000.0,
             None, spy=605.0, stop=None),
        # 3往復目: 決済の行（追証）で最小になる
        _row(9, datetime(2026, 11, 23, 22, 30), "entry", "regime_entry", 1_000_000.0,
             1_000_000.0, spy=600.0, stop=81_000.0),
        _row(10, datetime(2026, 11, 24, 22, 30), "noop", "daily_noop", 900_000.0,
             1_000_000.0, spy=560.0, stop=81_000.0, maintenance=0.31),
        _row(11, datetime(2026, 11, 25, 22, 30), "exit", "margin_call", 800_000.0,
             None, spy=540.0, stop=81_000.0, maintenance=0.24),
    ]  # fmt: skip
    df = build_regime_leverage_trip_excursions(list(reversed(rows)))

    assert len(df) == 3
    # 0.42（11-04）、0.35（11-05）、None、0.35（11-07）→ 最小 0.35 を最初に付けた 11-05
    assert df.iloc[0]["min_maintenance_ratio"] == pytest.approx(0.35)
    assert df.iloc[0]["min_maintenance_ratio_date"] == "2026-11-05"
    assert pd.isna(df.iloc[1]["min_maintenance_ratio"])
    assert pd.isna(df.iloc[1]["min_maintenance_ratio_date"])
    # 0.31（11-25）、決済の行 0.24（11-26）→ 決済の行が最小
    assert df.iloc[2]["exit_reason"] == "margin_call"
    assert df.iloc[2]["min_maintenance_ratio"] == pytest.approx(0.24)
    assert df.iloc[2]["min_maintenance_ratio_date"] == "2026-11-26"
