"""紙の口座の入金の部品の端の枝を直に確かめるテスト（#2930）。

期待値は、偽の入力から手で数えた値で書く。
"""

from unittest.mock import patch

import pandas as pd

from src.trading.paper_cash_events import (
    add_deposits_to_cash,
    deposits_between,
    first_deposit_day,
    time_weighted_equity,
)

_LOGGER = "src.trading.paper_cash_events.logger"


def _days(*values: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(v) for v in values])


def _equity(values: list[float]) -> pd.Series:
    index = _days("2026-04-06", "2026-04-07", "2026-04-08", "2026-04-09")
    return pd.Series(values, index=index[: len(values)], dtype=float)


# --- time_weighted_equity ---


def test_no_deposits_returns_equity_as_is() -> None:
    equity = _equity([100.0, 110.0])
    assert time_weighted_equity(equity, []) is equity


def test_empty_equity_returns_as_is() -> None:
    equity = pd.Series([], dtype=float)
    assert time_weighted_equity(equity, [(pd.Timestamp("2026-04-07"), 100.0)]) is equity


def test_deposit_not_above_equity_keeps_step_and_warns_once() -> None:
    # 2日目の評価額 50、入金 50 → 50 - 50 = 0 は正でないため段差を外さない
    equity = _equity([100.0, 50.0, 60.0])
    with patch(_LOGGER) as logger:
        result = time_weighted_equity(equity, [(pd.Timestamp("2026-04-07"), 50.0)])
    assert logger.warning.call_count == 1
    assert result.tolist() == [100.0, 50.0, 60.0]


def test_zero_amount_deposit_is_ignored() -> None:
    equity = _equity([100.0, 200.0, 220.0])
    with patch(_LOGGER) as logger:
        result = time_weighted_equity(equity, [(pd.Timestamp("2026-04-07"), 0.0)])
    assert logger.warning.call_count == 0
    assert result.tolist() == [100.0, 200.0, 220.0]


def test_deposit_on_or_before_first_day_is_not_removed() -> None:
    # 最初の日より前の入金は最初の日に寄り、最初の値に入っているため外さない
    equity = _equity([100.0, 120.0])
    deposits = [(pd.Timestamp("2026-04-01"), 50.0), (pd.Timestamp("2026-04-06"), 30.0)]
    result = time_weighted_equity(equity, deposits)
    assert result.tolist() == [100.0, 120.0]


def test_two_deposits_multiply_ratios() -> None:
    # 2日目: (200-100)/200 = 0.5、4日目: (400-200)/400 = 0.5
    # 倍率 [1, 0.5, 0.5, 0.25] → [100, 100, 100, 100]
    equity = _equity([100.0, 200.0, 200.0, 400.0])
    before = equity.copy()
    deposits = [(pd.Timestamp("2026-04-07"), 100.0), (pd.Timestamp("2026-04-09"), 200.0)]
    result = time_weighted_equity(equity, deposits)
    assert result.tolist() == [100.0, 100.0, 100.0, 100.0]
    pd.testing.assert_series_equal(equity, before)


# --- add_deposits_to_cash ---


def test_add_deposits_to_cash_edges() -> None:
    # 評価日は 4/6・4/7・4/9（4/8 は休み）
    index = _days("2026-04-06", "2026-04-07", "2026-04-09")
    cash_events = {pd.Timestamp("2026-04-06"): 1.0}
    deposits = [
        (pd.Timestamp("2026-04-03"), 10.0),  # 最初の日より前 → 4/6
        (pd.Timestamp("2026-04-07"), 5.0),  # 同じ日の1回目
        (pd.Timestamp("2026-04-07 15:30"), 7.0),  # 同じ日の2回目（時刻つき）
        (pd.Timestamp("2026-04-08"), 20.0),  # 休みの日 → 4/9
        (pd.Timestamp("2026-04-10"), 40.0),  # 最後の日より後 → 足さない
    ]
    add_deposits_to_cash(cash_events, deposits, index)
    assert cash_events == {
        pd.Timestamp("2026-04-06"): 11.0,
        pd.Timestamp("2026-04-07"): 12.0,
        pd.Timestamp("2026-04-09"): 20.0,
    }


# --- deposits_between ---

_DEPOSITS = [
    (pd.Timestamp("2026-04-06"), 1.0),
    (pd.Timestamp("2026-04-07"), 2.0),
    (pd.Timestamp("2026-04-08"), 4.0),
]


def test_deposits_between_excludes_after_includes_until() -> None:
    # 4/6 は after と同じため数えず、4/7 と 4/8（until と同じ）を数える: 2 + 4
    total = deposits_between(_DEPOSITS, pd.Timestamp("2026-04-06"), pd.Timestamp("2026-04-08"))
    assert total == 6.0
    assert isinstance(total, float)


def test_deposits_between_after_none_counts_from_start() -> None:
    assert deposits_between(_DEPOSITS, None, pd.Timestamp("2026-04-07")) == 3.0


def test_deposits_between_same_after_and_until_is_zero() -> None:
    day = pd.Timestamp("2026-04-07")
    assert deposits_between(_DEPOSITS, day, day) == 0.0


# --- first_deposit_day ---


def test_first_deposit_day_none_when_empty() -> None:
    assert first_deposit_day([]) is None


def test_first_deposit_day_is_earliest_normalized_day() -> None:
    deposits = [
        (pd.Timestamp("2026-04-08 15:30"), 1.0),
        (pd.Timestamp("2026-04-07 09:00"), 2.0),
    ]
    assert first_deposit_day(deposits) == pd.Timestamp("2026-04-07")
