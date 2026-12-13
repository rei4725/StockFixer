"""紙の保有の分割の直しの純な部品の境目のテスト（#3189）

split_factor_since・looks_like_split_gap・split_factor_between・_stamp_after_splits を
DB も時計も使わずに直に呼ぶ。期待値は今の split_adjust.py を読んで出した。
"""

import math
from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.trading.brokers.base import OrderSide
from src.trading.brokers.paper import split_adjust
from src.trading.brokers.paper.split_adjust import (
    _stamp_after_splits,
    adjust_order_for_splits,
    looks_like_split_gap,
    split_factor_between,
    split_factor_since,
)


def _splits(rows: dict) -> pd.Series:
    return pd.Series(list(rows.values()), index=pd.DatetimeIndex(list(rows.keys())))


class TestSplitFactorSince:
    def test_not_series_is_none(self) -> None:
        assert split_factor_since(None, "2026-03-01") is None
        assert split_factor_since([2.0], "2026-03-01") is None

    def test_empty_series_is_one(self) -> None:
        assert split_factor_since(pd.Series(dtype=float), "2026-03-01") == 1.0

    def test_same_jst_day_is_not_applied(self) -> None:
        splits = _splits({"2026-03-10": 2.0})
        assert split_factor_since(splits, datetime(2026, 3, 10, 23, 0)) == 1.0

    def test_next_day_is_applied(self) -> None:
        splits = _splits({"2026-03-10": 2.0})
        assert split_factor_since(splits, datetime(2026, 3, 9, 23, 0)) == 2.0

    def test_multiple_splits_multiply(self) -> None:
        splits = _splits({"2026-03-10": 2.0, "2026-05-10": 3.0})
        assert split_factor_since(splits, "2026-03-01") == 6.0

    @pytest.mark.parametrize("bad", [0.0, -2.0, float("nan")])
    def test_non_positive_or_nan_ratio_is_skipped(self, bad: float) -> None:
        splits = _splits({"2026-03-10": bad, "2026-03-20": 2.0})
        assert split_factor_since(splits, "2026-03-01") == 2.0

    def test_tz_aware_ex_date_from_15utc_is_next_jst_day(self) -> None:
        # UTC 3/9 15:00 は JST 3/10 0:00 なので、since が 3/9 なら当てる
        idx = pd.DatetimeIndex([pd.Timestamp("2026-03-09 15:00", tz="UTC")])
        splits = pd.Series([2.0], index=idx)
        assert split_factor_since(splits, "2026-03-09") == 2.0

    def test_tz_aware_ex_date_before_15utc_is_same_jst_day(self) -> None:
        # UTC 3/9 14:59 は JST 3/9 23:59 なので、since が 3/9 なら当てない
        idx = pd.DatetimeIndex([pd.Timestamp("2026-03-09 14:59", tz="UTC")])
        splits = pd.Series([2.0], index=idx)
        assert split_factor_since(splits, "2026-03-09") == 1.0

    def test_tz_aware_since_is_read_in_jst(self) -> None:
        # since の UTC 3/9 15:00 は JST 3/10 なので、3/10 の権利落ちは当てない
        splits = _splits({"2026-03-10": 2.0})
        since = pd.Timestamp("2026-03-09 15:00", tz="UTC")
        assert split_factor_since(splits, since) == 1.0


class TestLooksLikeSplitGap:
    def test_just_below_suspect_ratio_is_false(self) -> None:
        assert looks_like_split_gap(179.0, 100.0) is False

    def test_at_suspect_ratio_is_true(self) -> None:
        # 1.8 は 2.0 に丸まり、相対の差は 0.1 以内
        assert looks_like_split_gap(180.0, 100.0) is True

    def test_exact_two_is_true(self) -> None:
        assert looks_like_split_gap(200.0, 100.0) is True

    def test_within_tolerance_is_true(self) -> None:
        # 2.15 は 2.0 に丸まり、差 0.075
        assert looks_like_split_gap(215.0, 100.0) is True

    def test_beyond_tolerance_is_false(self) -> None:
        # 2.25 は round(4.5)=4 で 2.0 に丸まり、差 0.125 は 0.1 を超える
        assert looks_like_split_gap(225.0, 100.0) is False

    def test_reverse_direction_reads_the_same(self) -> None:
        assert looks_like_split_gap(100.0, 200.0) is True
        assert looks_like_split_gap(100.0, 179.0) is False
        assert looks_like_split_gap(100.0, 225.0) is False

    @pytest.mark.parametrize(
        ("avg", "cur"),
        [
            (0.0, 100.0),
            (-200.0, 100.0),
            (200.0, 0.0),
            (200.0, -100.0),
            (200.0, float("nan")),
            (float("nan"), 100.0),
        ],
    )
    def test_non_positive_or_nan_price_is_false(self, avg: float, cur: float) -> None:
        assert looks_like_split_gap(avg, cur) is False


class TestAdjustOrderNanPrice:
    """分割の記録が取れないとき、NaN の値段は飛ばし、ほかの値段で分割の確かめをする（#3204）"""

    @staticmethod
    def _run(limit_price: float, signal_price: float, open_price: float) -> object:
        con = MagicMock()
        con.execute.return_value.fetchone.return_value = None
        cm = MagicMock()
        cm.__enter__.return_value = con
        market_data = MagicMock()
        market_data.get_splits.return_value = None
        order = (int(OrderSide.SELL), 100, limit_price, signal_price, "2026-03-09 07:30:00")
        with patch.object(split_adjust, "_db_connection", return_value=cm):
            return adjust_order_for_splits(market_data, "7203", order, open_price)

    def test_nan_signal_without_other_gap_fills(self) -> None:
        result = self._run(0.0, float("nan"), 1000.0)
        assert result is not None
        qty, limit, signal = result
        assert (qty, limit) == (100, 0.0)
        assert math.isnan(signal)

    def test_nan_signal_with_split_like_limit_skips(self) -> None:
        assert self._run(2000.0, float("nan"), 1000.0) is None

    def test_nan_limit_with_split_like_signal_skips(self) -> None:
        assert self._run(float("nan"), 2000.0, 1000.0) is None

    def test_nan_limit_without_other_gap_fills(self) -> None:
        result = self._run(float("nan"), 1010.0, 1000.0)
        assert result is not None
        assert result[0] == 100
        assert result[2] == 1010.0


class TestSplitFactorBetween:
    def test_none_splits_is_one(self) -> None:
        assert split_factor_between(None, "2026-03-01", "2026-04-01") == 1.0

    def test_until_before_since_is_one(self) -> None:
        splits = _splits({"2026-03-10": 2.0})
        assert split_factor_between(splits, "2026-04-01", "2026-03-01") == 1.0

    def test_one_split_between_is_its_ratio(self) -> None:
        splits = _splits({"2026-03-10": 2.0, "2026-05-10": 3.0})
        assert split_factor_between(splits, "2026-03-01", "2026-04-01") == 2.0

    def test_no_split_between_is_one(self) -> None:
        splits = _splits({"2026-05-10": 3.0})
        assert split_factor_between(splits, "2026-03-01", "2026-04-01") == 1.0


class TestStampAfterSplits:
    _NOW = datetime(2026, 3, 10, 0, 30)

    def _stamp(self, splits: pd.Series, since: object) -> datetime:
        with patch.object(split_adjust, "_now_utc", return_value=self._NOW):
            return _stamp_after_splits(splits, since)

    def test_no_applied_split_returns_now(self) -> None:
        splits = _splits({"2026-03-01": 2.0})
        assert self._stamp(splits, "2026-03-05") == self._NOW

    def test_empty_splits_returns_now(self) -> None:
        assert self._stamp(pd.Series(dtype=float), "2026-03-05") == self._NOW

    def test_ex_date_after_now_returns_ex_date_midnight(self) -> None:
        splits = _splits({"2026-03-11": 2.0})
        assert self._stamp(splits, "2026-03-05") == datetime(2026, 3, 11, 0, 0)

    def test_ex_date_before_now_returns_now(self) -> None:
        splits = _splits({"2026-03-09": 2.0})
        assert self._stamp(splits, "2026-03-05") == self._NOW

    def test_latest_applied_ex_date_is_used(self) -> None:
        splits = _splits({"2026-03-11": 2.0, "2026-03-12": 3.0})
        assert self._stamp(splits, "2026-03-05") == datetime(2026, 3, 12, 0, 0)

    def test_non_positive_ratio_is_not_applied(self) -> None:
        splits = _splits({"2026-03-11": 0.0})
        assert self._stamp(splits, "2026-03-05") == self._NOW
