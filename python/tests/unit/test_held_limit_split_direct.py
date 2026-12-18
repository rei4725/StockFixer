"""split_adjusted_limit と _last_close を直に呼ぶテスト（#3558）"""

from datetime import datetime
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.trading.brokers.paper import split_adjust as sa
from src.trading.brokers.paper.held_limit import (
    HeldLimitBarUnreadableError,
    _last_close,
    split_adjusted_limit,
)

_CREATED_AT = datetime(2026, 12, 1, 6, 0)


def _hist(closes: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2026-12-01", periods=len(closes), freq="D")
    return pd.DataFrame({"Close": closes}, index=idx)


def _market_data(splits: object) -> MagicMock:
    md = MagicMock()
    if isinstance(splits, Exception):
        md.get_splits.side_effect = splits
    else:
        md.get_splits.return_value = splits
    # 記録待ちの段差を見る足は空にし、pending_split_after が [] を返すようにする
    md.get_ohlcv.return_value = pd.DataFrame()
    return md


class TestSplitAdjustedLimit:
    def test_no_record_and_split_like_gap_raises(self) -> None:
        md = _market_data(RuntimeError("取れない"))
        with pytest.raises(HeldLimitBarUnreadableError):
            split_adjusted_limit(md, "7203", 2000.0, _CREATED_AT, _hist([1000.0]))

    def test_no_record_and_close_ratio_returns_limit(self) -> None:
        md = _market_data(None)
        result = split_adjusted_limit(md, "7203", 1000.0, _CREATED_AT, _hist([980.0]))
        assert result == 1000.0

    def test_no_record_and_unreadable_close_returns_limit(self) -> None:
        md = _market_data(None)
        result = split_adjusted_limit(md, "7203", 2000.0, _CREATED_AT, pd.DataFrame())
        assert result == 2000.0

    def test_no_new_split_with_pending_step_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        md = _market_data(pd.Series(dtype=float))
        pending = MagicMock(return_value=[("2026-12-05", 2.0)])
        monkeypatch.setattr(sa, "pending_split_after", pending)
        with pytest.raises(HeldLimitBarUnreadableError):
            split_adjusted_limit(md, "7203", 1000.0, _CREATED_AT, _hist([1000.0]))
        assert pending.call_args.args[1] == "7203"

    def test_no_new_split_without_pending_step_returns_limit(self) -> None:
        md = _market_data(pd.Series(dtype=float))
        result = split_adjusted_limit(md, "7203", 1000.0, _CREATED_AT, _hist([1000.0]))
        assert result == 1000.0

    def test_split_after_order_divides_limit(self) -> None:
        splits = pd.Series([2.0], index=pd.to_datetime(["2026-12-05"]))
        md = _market_data(splits)
        result = split_adjusted_limit(md, "7203", 1000.0, _CREATED_AT, _hist([500.0]))
        assert result == 500.0

    def test_dot_t_symbol_is_stripped_then_reattached(self) -> None:
        md = _market_data(pd.Series(dtype=float))
        split_adjusted_limit(md, "7203.T", 1000.0, _CREATED_AT, _hist([1000.0]))
        md.get_splits.assert_called_once_with("7203.T")


class TestLastClose:
    def test_empty_returns_none(self) -> None:
        assert _last_close(pd.DataFrame()) is None

    def test_missing_close_column_returns_none(self) -> None:
        assert _last_close(pd.DataFrame({"Open": [1.0, 2.0]})) is None

    def test_all_nan_returns_none(self) -> None:
        assert _last_close(_hist([np.nan, np.nan])) is None

    def test_trailing_nan_is_skipped(self) -> None:
        assert _last_close(_hist([100.0, 120.0, np.nan])) == 120.0
