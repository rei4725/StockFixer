"""流れの表の stop_cushion・shares・stop_price_jpy を建てた後の分割で直す（#3378）のテスト。

DB と yfinance には触らない。
"""

import sys
from datetime import date, datetime
from io import StringIO
from typing import Any, Optional

import pandas as pd
import pytest
import run_regime_leverage_trend

from src.reporting.regime_leverage_trend import build_regime_leverage_trend
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot

_ENTRY_AT = datetime(2026, 11, 17, 23, 0)


def _row(
    row_id: int,
    executed_at: datetime,
    reason: str,
    spy_price: float,
    shares: float = 16.0,
    stop_price: Optional[float] = 80_000.0,
    entry_date: Optional[datetime] = _ENTRY_AT,
) -> RegimeLeverageSnapshot:
    return RegimeLeverageSnapshot(
        id=row_id,
        executed_at=executed_at,
        action="entry" if reason == "regime_entry" else "noop",
        reason=reason,
        spy_price_usd=spy_price,
        usdjpy_rate=150.0,
        shares=shares,
        entry_date=entry_date,
        entry_price_jpy=90_000.0,
        entry_commission_jpy=0.0,
        equity_at_entry_jpy=1_000_000.0,
        stop_price_jpy=stop_price,
        equity_now_jpy=1_000_000.0,
        maintenance_ratio=0.5,
    )


def _rows_across_split() -> list[RegimeLeverageSnapshot]:
    """米国の 2026-11-19 の足まで 600 ドル、権利落ちの 2026-11-20 の足から 300 ドル（1対2）。

    行の executed_at は日本時間の朝（UTC の前の日の 22:30）で、UTC の日付がその行の足の日。
    stop_price_jpy と shares は建てた日の単位のまま書かれている（#3367）。
    """
    return [
        _row(1, _ENTRY_AT, "regime_entry", 600.0),
        _row(2, datetime(2026, 11, 19, 22, 30), "daily_noop", 600.0),
        _row(3, datetime(2026, 11, 20, 22, 30), "daily_noop", 300.0),
    ]


def _factor_with_split_on_nov_20(since: Any) -> Optional[float]:
    """2026-11-20 に 1対2 の分割がある記録で、since の日より後の分割の比の積"""
    return 2.0 if pd.Timestamp(since).date() < date(2026, 11, 20) else 1.0


def test_split_after_entry_keeps_cushion_at_pre_split_level():
    df = build_regime_leverage_trend(
        _rows_across_split(), split_factor=_factor_with_split_on_nov_20
    )

    before, after = df.iloc[1], df.iloc[2]
    # 600 × 150 / 80000 - 1 = 0.125
    assert before["stop_cushion"] == pytest.approx(0.125)
    assert before["shares"] == pytest.approx(16.0)
    assert before["stop_price_jpy"] == pytest.approx(80_000.0)
    # 分割の後の行は今の単位に直す: 300 × 150 / 40000 - 1 = 0.125
    assert after["stop_cushion"] == pytest.approx(before["stop_cushion"])
    assert after["shares"] == pytest.approx(32.0)
    assert after["stop_price_jpy"] == pytest.approx(40_000.0)


def test_unknown_split_factor_leaves_cushion_empty():
    df = build_regime_leverage_trend(_rows_across_split(), split_factor=lambda since: None)

    for _, day in df.iterrows():
        assert pd.isna(day["stop_cushion"])
    # 直せない行の株数と損切りの線は、建てた日の単位のまま出す
    assert df.iloc[2]["shares"] == pytest.approx(16.0)
    assert df.iloc[2]["stop_price_jpy"] == pytest.approx(80_000.0)


def test_no_split_keeps_table_unchanged():
    rows = _rows_across_split()[:2] + [
        _row(3, datetime(2026, 11, 20, 22, 30), "daily_noop", 610.0),
        _row(4, datetime(2026, 11, 21, 22, 30), "weekly_noop", 620.0, 0.0, None, None),
    ]
    plain = build_regime_leverage_trend(rows)
    adjusted = build_regime_leverage_trend(rows, split_factor=lambda since: 1.0)

    pd.testing.assert_frame_equal(adjusted, plain)


class _FakeMarketData:
    """分割の記録と直近の足だけを返す模擬。呼ばれた回数を数える"""

    def __init__(self, splits: Any, closes: list[float]) -> None:
        self._splits = splits
        self._closes = closes
        self.calls = 0

    def get_splits(self, symbol: str) -> Any:
        self.calls += 1
        return self._splits

    def get_ohlcv(self, symbol: str, period: str) -> pd.DataFrame:
        self.calls += 1
        index = pd.bdate_range(end="2026-11-20", periods=len(self._closes))
        return pd.DataFrame({"Close": self._closes}, index=index)


def _run_cli(monkeypatch, capsys, market_data: _FakeMarketData) -> pd.DataFrame:
    monkeypatch.setattr(
        run_regime_leverage_trend,
        "load_regime_leverage_log",
        lambda since=None: _rows_across_split(),
    )
    monkeypatch.setattr(run_regime_leverage_trend, "YFinanceMarketDataAdapter", lambda: market_data)
    monkeypatch.setattr(sys, "argv", ["run_regime_leverage_trend.py", "--format", "csv"])
    run_regime_leverage_trend.main()
    return pd.read_csv(StringIO(capsys.readouterr().out))


def test_cli_reads_recorded_split_and_adjusts_cushion(monkeypatch, capsys):
    splits = pd.Series([2.0], index=pd.DatetimeIndex(["2026-11-20"]))
    market_data = _FakeMarketData(splits, [300.0] * 8)

    df = _run_cli(monkeypatch, capsys, market_data)

    assert df["stop_cushion"].tolist() == pytest.approx([0.125, 0.125, 0.125])
    assert df["shares"].tolist() == pytest.approx([16.0, 16.0, 32.0])
    # 分割の記録と足は1回ずつしか読まない
    assert market_data.calls == 2


def test_cli_pending_split_step_leaves_cushion_empty(monkeypatch, capsys):
    # 分割の記録には無いが、直近の足が 2026-11-20 に半分になる（記録待ちの段差）
    market_data = _FakeMarketData(pd.Series(dtype=float), [600.0] * 7 + [300.0])

    df = _run_cli(monkeypatch, capsys, market_data)

    assert df["stop_cushion"].isna().all()


def test_cli_without_split_record_leaves_cushion_empty(monkeypatch, capsys):
    df = _run_cli(monkeypatch, capsys, _FakeMarketData(None, [300.0] * 8))

    assert df["stop_cushion"].isna().all()
