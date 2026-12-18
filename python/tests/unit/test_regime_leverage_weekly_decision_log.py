"""ユニットテスト: レジームレバレッジ戦略の週次の回は、判定の材料と株数0の道をINFOで出す(#2220)。

最後の足(2026-11-06 金曜)の手前は終値500ドルで、200日線はほぼ500ドルになる。最後の足の
終値を510ドルにすると線の上、490ドルにすると線の下になる。ログを足しても、戻り値の全部の欄と
insert_snapshot に渡す値は変わらない。
"""

import dataclasses
import logging
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from tests.unit.split_step_bars import no_split_step_bars

from src.trading.regime_leverage_strategy.indicators import build_weekly_frame
from src.trading.regime_leverage_strategy.service import (
    compute_equity_now,
    run_regime_leverage_weekly_check,
)
from src.trading.regime_leverage_strategy.types import (
    RegimeLeverageDecision,
    RegimeLeverageSnapshot,
)

_SERVICE = "src.trading.regime_leverage_strategy.service"
_JST = ZoneInfo("Asia/Tokyo")
_FRIDAY = "2026-11-06"
_SCHEDULED = datetime(2026, 11, 7, 6, 30, tzinfo=_JST)
_ABOVE = 510.0
_BELOW = 490.0
_USDJPY = 146.0
_SMALL_CASH_JPY = 1_000.0
_MATERIAL = "判定の材料"
_ZERO_SHARES = "株数が0のため建てません"


def _frame(close: float) -> pd.DataFrame:
    idx = pd.bdate_range(end=_FRIDAY, periods=260)
    df = pd.DataFrame(
        {"Open": 500.0, "High": 515.0, "Low": 485.0, "Close": 500.0, "Volume": 1_000_000.0},
        index=idx,
    )
    df.loc[idx[-1], "Close"] = close
    return df


def _snapshot(shares: float, equity_now_jpy: float) -> RegimeLeverageSnapshot:
    held = shares > 0
    return RegimeLeverageSnapshot(
        id=1,
        executed_at=datetime(2026, 11, 5),
        action="noop",
        reason="daily_noop" if held else "initial_stop",
        spy_price_usd=500.0,
        usdjpy_rate=_USDJPY,
        shares=shares,
        entry_date=datetime(2026, 6, 1) if held else None,
        entry_price_jpy=72500.0 if held else None,
        entry_commission_jpy=0.0 if held else None,
        equity_at_entry_jpy=1_000_000.0 if held else None,
        stop_price_jpy=65000.0 if held else None,
        equity_now_jpy=equity_now_jpy,
        maintenance_ratio=None,
    )


def _run(df: pd.DataFrame, snapshot, rows: list) -> RegimeLeverageDecision:
    class _Frozen(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[no-untyped-def, override]
            if tz is not None:
                return _SCHEDULED.astimezone(tz)
            return _SCHEDULED.astimezone(timezone.utc).replace(tzinfo=None)

    port = MagicMock()
    port.get_splits.return_value = pd.Series(dtype=float)  # 分割の無い銘柄(#3367)
    port.get_ohlcv.return_value = no_split_step_bars()
    port.get_stock_data.return_value = df
    port.get_forex_data.return_value = pd.DataFrame(
        {"Close": [_USDJPY]}, index=[pd.Timestamp(_FRIDAY)]
    )
    with (
        patch(f"{_SERVICE}.datetime", _Frozen),
        patch(f"{_SERVICE}.get_latest_snapshot", return_value=snapshot),
        patch(f"{_SERVICE}.insert_snapshot", side_effect=rows.append),
    ):
        return run_regime_leverage_weekly_check(port)


def _cash_noop(cash_jpy: float, close: float) -> RegimeLeverageDecision:
    return RegimeLeverageDecision(
        action="noop",
        reason="weekly_noop",
        spy_price_usd=close,
        usdjpy_rate=_USDJPY,
        shares=0.0,
        entry_date=None,
        entry_price_jpy=None,
        entry_commission_jpy=None,
        equity_at_entry_jpy=None,
        stop_price_jpy=None,
        equity_now_jpy=cash_jpy,
        maintenance_ratio=None,
    )


def _held_noop(snapshot: RegimeLeverageSnapshot) -> RegimeLeverageDecision:
    return RegimeLeverageDecision(
        action="noop",
        reason="weekly_noop",
        spy_price_usd=_ABOVE,
        usdjpy_rate=_USDJPY,
        shares=snapshot.shares,
        entry_date=snapshot.entry_date,
        entry_price_jpy=snapshot.entry_price_jpy,
        entry_commission_jpy=snapshot.entry_commission_jpy,
        equity_at_entry_jpy=snapshot.equity_at_entry_jpy,
        stop_price_jpy=snapshot.stop_price_jpy,
        equity_now_jpy=compute_equity_now(snapshot, _ABOVE * _USDJPY, _SCHEDULED),
        maintenance_ratio=None,
    )


def _material_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if _MATERIAL in r.getMessage()]


def _zero_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if _ZERO_SHARES in r.getMessage()]


def _assert_material(line: str, close: float, held: bool, cash: str) -> None:
    last = build_weekly_frame(_frame(close)).iloc[-1]
    ma200 = float(last["MA200"])
    atr14 = float(last["ATR14"])
    assert f"week_close_usd={close:.4f}" in line
    assert f"ma200_usd={ma200:.4f}" in line
    assert f"atr14_usd={atr14:.4f}" in line
    assert f"distance_from_ma200={close / ma200 - 1:.4f}" in line
    assert f"held={held}" in line
    assert f"cash_jpy={cash}" in line


def test_unheld_regime_down_logs_material_only(caplog):
    """未保有でレジームが下の回は、材料の1行だけを出し、戻り値と書く行は今までどおりであること"""
    rows: list = []
    with caplog.at_level(logging.INFO, logger=_SERVICE):
        decision = _run(_frame(_BELOW), None, rows)

    from config.settings import REGIME_LEVERAGE_INITIAL_CAPITAL_JPY

    lines = _material_lines(caplog)
    assert len(lines) == 1
    _assert_material(lines[0], _BELOW, False, f"{REGIME_LEVERAGE_INITIAL_CAPITAL_JPY:.0f}")
    assert "distance_from_ma200=-" in lines[0]
    assert _zero_lines(caplog) == []
    expected = _cash_noop(REGIME_LEVERAGE_INITIAL_CAPITAL_JPY, _BELOW)
    assert dataclasses.asdict(decision) == dataclasses.asdict(expected)
    assert rows == [decision]


def test_unheld_zero_shares_logs_material_and_zero_path(caplog):
    """未保有で株数0の回は、材料の行と株数0の道の行を出し、戻り値と書く行は今までどおりであること"""
    rows: list = []
    snapshot = _snapshot(0.0, _SMALL_CASH_JPY)
    with caplog.at_level(logging.INFO, logger=_SERVICE):
        decision = _run(_frame(_ABOVE), snapshot, rows)

    from config.settings import REGIME_LEVERAGE_RATIO, REGIME_LEVERAGE_SLIPPAGE_PCT

    lines = _material_lines(caplog)
    assert len(lines) == 1
    _assert_material(lines[0], _ABOVE, False, f"{_SMALL_CASH_JPY:.0f}")
    zero = _zero_lines(caplog)
    assert len(zero) == 1
    notional = (_SMALL_CASH_JPY / _USDJPY) * REGIME_LEVERAGE_RATIO
    entry_price = _ABOVE * (1 + REGIME_LEVERAGE_SLIPPAGE_PCT)
    assert f"notional_target_usd={notional:.4f}" in zero[0]
    assert f"entry_price_usd={entry_price:.4f}" in zero[0]
    expected = _cash_noop(_SMALL_CASH_JPY, _ABOVE)
    assert dataclasses.asdict(decision) == dataclasses.asdict(expected)
    assert rows == [decision]


def test_held_logs_material_only(caplog):
    """保有中の回は、材料の1行だけを出し(現金は None)、戻り値と書く行は今までどおりであること"""
    rows: list = []
    snapshot = _snapshot(27.0, 1_000_000.0)
    with caplog.at_level(logging.INFO, logger=_SERVICE):
        decision = _run(_frame(_ABOVE), snapshot, rows)

    lines = _material_lines(caplog)
    assert len(lines) == 1
    _assert_material(lines[0], _ABOVE, True, "None")
    assert _zero_lines(caplog) == []
    assert dataclasses.asdict(decision) == dataclasses.asdict(_held_noop(snapshot))
    assert rows == [decision]


@pytest.mark.parametrize("close, reason", [(_ABOVE, "regime_entry"), (_BELOW, "regime_flip")])
def test_entry_and_flip_keep_reason_without_zero_line(caplog, close, reason):
    """建てる回と転換の回の reason は今までどおりで、株数0の道の行は出ないこと"""
    rows: list = []
    snapshot = None if reason == "regime_entry" else _snapshot(27.0, 1_000_000.0)
    with caplog.at_level(logging.INFO, logger=_SERVICE):
        decision = _run(_frame(close), snapshot, rows)

    assert decision.reason == reason
    assert len(_material_lines(caplog)) == 1
    assert _zero_lines(caplog) == []
    assert rows == [decision]
