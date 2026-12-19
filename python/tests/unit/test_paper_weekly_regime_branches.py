"""paper_weekly_regime の部品の枝を直に呼ぶテスト（#3689）。

SPY かドル円の欠け・時差つきの約定時刻・同じ日の行・記録の前の週・評価額0 の扱いが、
後の分割や手直しで黙って変わらないことを確かめる。
"""

import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from src.trading.paper_weekly_regime import (
    _gross,
    _utc_day,
    build_regime_core_series,
    regime_core_week,
)

JST = timezone(timedelta(hours=9))


def _row(row_id, when, shares=10, spy=100.0, fx=150.0, equity=1e6, action="noop"):
    return SimpleNamespace(
        id=row_id,
        executed_at=when,
        action=action,
        reason="daily_noop",
        shares=shares,
        spy_price_usd=spy,
        usdjpy_rate=fx,
        equity_now_jpy=equity,
    )


def _week_rows(overrides=None):
    """2026-10-09（金）と 2026-10-12〜16 の6日の行。overrides は日付の文字列 → 欄の差し替え。"""
    overrides = overrides or {}
    days = ["2026-10-09"] + [
        d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-10-12", "2026-10-16")
    ]
    rows = []
    for i, day in enumerate(days, start=1):
        when = datetime.fromisoformat(day).replace(hour=22, minute=30)
        rows.append(_row(i, when, **overrides.get(day, {})))
    return rows


def _week(rows):
    core = build_regime_core_series(rows)
    assert core is not None
    return regime_core_week(
        core,
        base_day=pd.Timestamp("2026-10-09"),
        week_start=pd.Timestamp("2026-10-12"),
        week_end=pd.Timestamp("2026-10-16"),
    )


# 枝1: SPY かドル円が None の行の時価は NaN になり、比率から外れる


def test_gross_is_nan_when_spy_missing():
    assert math.isnan(_gross(_row(1, datetime(2026, 10, 12), spy=None)))


def test_gross_is_nan_when_fx_missing():
    assert math.isnan(_gross(_row(1, datetime(2026, 10, 12), fx=None)))


def test_gross_is_zero_without_shares_even_if_prices_missing():
    assert _gross(_row(1, datetime(2026, 10, 12), shares=0, spy=None, fx=None)) == 0.0


def test_gross_uses_abs_shares_times_spy_times_fx():
    assert _gross(_row(1, datetime(2026, 10, 12), shares=-10)) == pytest.approx(150000.0)


def test_week_drops_missing_price_on_first_record_day_from_exposure():
    # 記録の最初の日 10-09 は SPY が欠け（前の値が無く NaN のまま dropna で外れる）
    # 10-14 は SPY が倍（比率 0.3）、ほかは 0.15
    week = _week(_week_rows({"2026-10-09": {"spy": None}, "2026-10-14": {"spy": 200.0}}))
    assert week is not None
    # 週の日は 10-09・12・13・14・15 の5日。10-09 が外れて4日
    assert week.exposure == pytest.approx((0.15 * 3 + 0.3) / 4)
    assert week.max_exposure == pytest.approx(0.3)


def test_week_fills_missing_price_mid_week_with_previous_gross():
    # 週の途中の 10-13 の SPY の欠けは、_on_days の ffill で前の日 10-12 の時価（0.15）になる
    week = _week(_week_rows({"2026-10-13": {"spy": None}, "2026-10-14": {"spy": 200.0}}))
    assert week is not None
    # 10-09・12・13・14・15 の5日がすべて残る
    assert week.exposure == pytest.approx((0.15 * 4 + 0.3) / 5)
    assert week.max_exposure == pytest.approx(0.3)


# 枝2: 時差つきの executed_at を UTC の日に直す


def test_utc_day_converts_jst_morning_to_previous_us_day():
    assert _utc_day(datetime(2026, 10, 13, 7, 30, tzinfo=JST)) == pd.Timestamp("2026-10-12")


def test_utc_day_keeps_naive_date():
    assert _utc_day(datetime(2026, 10, 13, 7, 30)) == pd.Timestamp("2026-10-13")


def test_series_indexes_jst_row_on_us_day():
    core = build_regime_core_series([_row(1, datetime(2026, 10, 13, 7, 30, tzinfo=JST))])
    assert core is not None
    assert list(core.equity.index) == [pd.Timestamp("2026-10-12")]


# 枝3: 同じ UTC の日に複数の行があるとき、id の大きい行が残る（渡す順によらない）


@pytest.mark.parametrize("order", [(3, 5), (5, 3)])
def test_same_day_keeps_larger_id(order):
    rows = {
        3: _row(3, datetime(2026, 10, 12, 14, 0), equity=900000.0, spy=100.0),
        5: _row(5, datetime(2026, 10, 12, 22, 30), equity=950000.0, spy=110.0),
    }
    core = build_regime_core_series([rows[i] for i in order])
    assert core is not None
    assert list(core.equity.index) == [pd.Timestamp("2026-10-12")]
    assert core.equity.iloc[0] == 950000.0
    assert core.gross.iloc[0] == pytest.approx(10 * 110.0 * 150.0)


def test_same_us_day_from_jst_and_utc_rows_keeps_larger_id():
    # id 5 は日本時間 10-13 07:30（UTC 10-12）、id 3 は UTC 10-12 の時差の無い行
    rows = [
        _row(5, datetime(2026, 10, 13, 7, 30, tzinfo=JST), equity=950000.0),
        _row(3, datetime(2026, 10, 12, 14, 0), equity=900000.0),
    ]
    core = build_regime_core_series(rows)
    assert core is not None
    assert core.equity.to_dict() == {pd.Timestamp("2026-10-12"): 950000.0}


def test_series_is_none_without_rows():
    assert build_regime_core_series([]) is None


# 枝4: base_day が記録の始まりより前なら None


def test_week_before_first_record_is_none():
    core = build_regime_core_series(_week_rows())
    assert core is not None
    assert (
        regime_core_week(
            core,
            base_day=pd.Timestamp("2026-10-02"),
            week_start=pd.Timestamp("2026-10-05"),
            week_end=pd.Timestamp("2026-10-09"),
        )
        is None
    )


def test_week_with_base_on_first_record_is_returned():
    week = _week(_week_rows())
    assert week is not None
    assert week.weekly_return == pytest.approx(0.0)
    assert week.exposure == pytest.approx(0.15)


# 枝5: 評価額0 の日は比率から外し、base_value が 0 なら騰落は None、比率が空なら None


def test_zero_base_equity_gives_none_return_and_skips_day():
    # 記録の最初の日（10-09）の評価額が 0、10-12 の比率は 0.3、ほかは 0.15
    week = _week(_week_rows({"2026-10-09": {"equity": 0.0}, "2026-10-12": {"spy": 200.0}}))
    assert week is not None
    assert week.weekly_return is None
    # 10-09 が外れて 10-12〜15 の4日
    assert week.exposure == pytest.approx((0.3 + 0.15 * 3) / 4)
    assert week.max_exposure == pytest.approx(0.3)


def test_all_zero_equity_gives_none_everywhere():
    rows = _week_rows(
        {
            d: {"equity": 0.0}
            for d in [
                "2026-10-09",
                "2026-10-12",
                "2026-10-13",
                "2026-10-14",
                "2026-10-15",
                "2026-10-16",
            ]
        }
    )
    week = _week(rows)
    assert week is not None
    assert week.weekly_return is None
    assert week.exposure is None
    assert week.max_exposure is None


def test_all_missing_prices_gives_none_exposure_but_return():
    overrides = {
        d: {"spy": None}
        for d in ["2026-10-09", "2026-10-12", "2026-10-13", "2026-10-14", "2026-10-15"]
    }
    overrides["2026-10-16"] = {"spy": None, "equity": 1.1e6}
    week = _week(_week_rows(overrides))
    assert week is not None
    assert week.weekly_return == pytest.approx(0.1)
    assert week.exposure is None
    assert week.max_exposure is None
