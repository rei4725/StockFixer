"""ユニットテスト: 配分戦略の流れの表を建てた後の分割で直す（#3388）"""

import logging
import sys
from datetime import datetime

import pandas as pd
import pytest
import run_allocation_trend

from src.reporting.allocation_trend import TREND_COLUMNS, build_allocation_trend
from src.trading.allocation_strategy.equity import _factor, build_allocation_equity_series
from src.trading.allocation_strategy.types import AllocationSnapshot


def _snapshot(id_, executed_at, tqqq_qty_after, shy_qty_after, cash_after):
    return AllocationSnapshot(
        id=id_,
        executed_at=executed_at,
        action="initial",
        tqqq_price=0.0,
        shy_price=0.0,
        tqqq_qty_before=0.0,
        shy_qty_before=0.0,
        cash_before=0.0,
        tqqq_qty_after=tqqq_qty_after,
        shy_qty_after=shy_qty_after,
        cash_after=cash_after,
    )


_INDEX = pd.bdate_range(start="2026-01-05", periods=4)  # 1/5〜1/8
# 1/7 に 1:2 の分割。終値は分割の前の日まで調整された値段で来る（100 → 50）
_TQQQ_SPLITS = pd.Series([2.0], index=pd.DatetimeIndex(["2026-01-07"]))
_TQQQ_CLOSE = [50.0, 60.0, 45.0, 55.0]


def _case():
    snapshots = [_snapshot(1, datetime(2026, 1, 5, 21, 0), 8.0, 2.0, 0.0)]
    tqqq = pd.Series(_TQQQ_CLOSE, index=_INDEX)
    shy = pd.Series([100.0] * 4, index=_INDEX)
    return snapshots, tqqq, shy


def test_split_after_row_matches_equity_series_and_weight():
    snapshots, tqqq, shy = _case()
    empty = pd.Series(dtype=float)

    df = build_allocation_trend(
        snapshots,
        tqqq,
        shy,
        _INDEX,
        target_ratio=0.8,
        tqqq_split_factor=lambda since: _factor(_TQQQ_SPLITS, since),
        shy_split_factor=lambda since: _factor(empty, since),
    )
    expected = build_allocation_equity_series(
        snapshots, tqqq, shy, _INDEX, tqqq_splits=_TQQQ_SPLITS, shy_splits=empty
    )

    assert df["equity"].tolist() == expected.tolist()
    # 8株は分割の後の単位で 16株。1/5 は 16 × 50 = 800、SHY 200 で比率は分割の前と同じ 0.8
    assert df["tqqq_value"].tolist() == [800.0, 960.0, 720.0, 880.0]
    assert df["tqqq_weight"].iloc[0] == pytest.approx(0.8)


def test_without_split_factor_keeps_entry_units():
    snapshots, tqqq, shy = _case()

    df = build_allocation_trend(snapshots, tqqq, shy, _INDEX, target_ratio=0.8)

    assert df["tqqq_value"].tolist() == [400.0, 480.0, 360.0, 440.0]


class _SplitAdapter:
    splits: dict = {}

    def get_stock_data(self, symbol, market, start, end):
        close = _TQQQ_CLOSE if symbol == "TQQQ" else [100.0] * 4
        return pd.DataFrame({"Close": close}, index=_INDEX)

    def get_splits(self, symbol):
        value = _SplitAdapter.splits[symbol]
        if isinstance(value, Exception):
            raise value
        return value


def _patch_cli(monkeypatch, splits):
    _SplitAdapter.splits = splits
    snapshots, _, _ = _case()
    monkeypatch.setattr(run_allocation_trend, "list_snapshots", lambda: snapshots)
    monkeypatch.setattr(run_allocation_trend, "YFinanceMarketDataAdapter", _SplitAdapter)
    monkeypatch.setattr(run_allocation_trend, "_today", lambda: pd.Timestamp("2026-01-08"))
    monkeypatch.setattr(run_allocation_trend, "ALLOCATION_STRATEGY_TQQQ_SYMBOL", "TQQQ")
    monkeypatch.setattr(run_allocation_trend, "ALLOCATION_STRATEGY_BOND_SYMBOL", "SHY")
    monkeypatch.setattr(run_allocation_trend, "ALLOCATION_STRATEGY_TQQQ_RATIO", 0.8)
    monkeypatch.setattr(sys, "argv", ["run_allocation_trend.py", "--format", "csv"])


def test_cli_adjusts_rows_with_recorded_split(monkeypatch, capsys):
    _patch_cli(monkeypatch, {"TQQQ": _TQQQ_SPLITS, "SHY": pd.Series(dtype=float)})

    run_allocation_trend.main()

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5
    assert lines[1].startswith("2026-01-05,800.0,200.0,0.0,1000.0,0.8,")


@pytest.mark.parametrize("failure", [None, RuntimeError("down")])
def test_cli_empty_when_split_record_unavailable(monkeypatch, capsys, caplog, failure):
    _patch_cli(monkeypatch, {"TQQQ": failure, "SHY": pd.Series(dtype=float)})

    run_allocation_trend.main()

    assert capsys.readouterr().out.strip() == ",".join(TREND_COLUMNS)


class _NoSplitsAdapter:
    def get_stock_data(self, symbol, market, start, end):
        return pd.DataFrame({"Close": [100.0] * 4}, index=_INDEX)


def test_cli_empty_with_warning_when_adapter_lacks_get_splits(monkeypatch, capsys, caplog):
    _patch_cli(monkeypatch, {})
    monkeypatch.setattr(run_allocation_trend, "YFinanceMarketDataAdapter", _NoSplitsAdapter)

    with caplog.at_level(logging.WARNING):
        run_allocation_trend.main()

    assert capsys.readouterr().out.strip() == ",".join(TREND_COLUMNS)
    assert "分割の記録が取れないため表は空" in caplog.text


def test_cli_empty_when_unrecorded_split_step(monkeypatch, capsys):
    # 終値は 1/7 に半分へ段差があるのに、分割の記録が空（記録待ち）
    _patch_cli(monkeypatch, {"TQQQ": pd.Series(dtype=float), "SHY": pd.Series(dtype=float)})
    monkeypatch.setattr(
        _SplitAdapter,
        "get_stock_data",
        lambda self, symbol, market, start, end: pd.DataFrame(
            {"Close": [100.0, 100.0, 50.0, 50.0] if symbol == "TQQQ" else [100.0] * 4},
            index=_INDEX,
        ),
    )

    run_allocation_trend.main()

    assert capsys.readouterr().out.strip() == ",".join(TREND_COLUMNS)
