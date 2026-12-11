"""差分の足に四本値の欠けた足（出来高だけある行）が来たときの扱いのテスト（#3030）"""

import contextlib
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from tests.unit.macro_frames_stub import additional_macro_frame, cross_asset_frame

from src.market_data import stale_bar_lag
from src.market_data.pipeline import fetch_stock_data_with_features
from src.market_data.saver import save_raw_ohlcv
from src.utils.db._bulk import _prepare_rows

_DB_LATEST = "2026-12-09"
_NAN_BAR_DAY = "2026-12-10"


def _bars(last_date: str, periods: int = 80) -> pd.DataFrame:
    """last_date で終わる平日の四本値のそろった足を作る。"""
    return pd.DataFrame(
        {
            "Open": np.linspace(100, 120, periods),
            "High": np.linspace(101, 121, periods),
            "Low": np.linspace(99, 119, periods),
            "Close": np.linspace(100, 120, periods),
            "Volume": np.arange(periods, dtype=float) * 10 + 1000,
        },
        index=pd.bdate_range(end=last_date, periods=periods),
    )


def _nan_ohlc_bar() -> pd.DataFrame:
    """四本値が NaN で出来高だけある1行（2026-12-10 の jp/1570 の形）。"""
    return pd.DataFrame(
        {
            "Open": [np.nan],
            "High": [np.nan],
            "Low": [np.nan],
            "Close": [np.nan],
            "Volume": [1500000.0],
            "Dividends": [0.0],
            "Stock Splits": [0.0],
            "Capital Gains": [0.0],
        },
        index=pd.DatetimeIndex([_NAN_BAR_DAY]),
    )


@patch("src.market_data.pipeline.resolve_article", return_value=None)
@patch("src.market_data.pipeline.backfill_old_bars", return_value=None)
@patch("src.market_data.pipeline.fetch_pageview_features", return_value=None)
@patch("src.market_data.pipeline.fetch_news_sentiment_with_llm", return_value=None)
@patch(
    "src.market_data.pipeline.fetch_additional_macro_features", side_effect=additional_macro_frame
)
@patch("src.market_data.pipeline.fetch_cross_asset_features", side_effect=cross_asset_frame)
@patch("src.market_data.pipeline._warmup_bars", return_value=None)
@patch("src.market_data.pipeline.should_fetch_fresh_data", return_value=True)
@patch("src.market_data.pipeline.get_stock_data")
@patch("src.market_data.pipeline.get_raw_ohlcv_from_db")
class TestDiffFetchDropsNanOhlcBars(unittest.TestCase):
    """差分の道で、四本値の欠けた足を merge の前に落とす"""

    def setUp(self):
        stale_bar_lag.reset_stale_bar_lags()
        self.addCleanup(stale_bar_lag.reset_stale_bar_lags)

    def _fetch(self, mock_from_db, mock_get_data, fresh: pd.DataFrame):
        mock_from_db.return_value = _bars(_DB_LATEST)
        mock_get_data.return_value = fresh
        return fetch_stock_data_with_features(
            market="jp",
            symbol="1570",
            start_date="2021-12-10",
            end_date=_NAN_BAR_DAY,
            defer_raw_save=True,
        )

    def test_nan_ohlc_bar_is_not_merged_or_saved(self, mock_from_db, mock_get_data, *_mocks):
        """特徴量の最後の行は前の営業日のままで、保存の足にも入らない"""
        with self.assertLogs("src.market_data", level="WARNING") as logs:
            result = self._fetch(mock_from_db, mock_get_data, _nan_ohlc_bar())

        self.assertIsNotNone(result)
        _market, _symbol, data, raw, _quality = result
        self.assertEqual(data.index.max(), pd.Timestamp(_DB_LATEST))
        self.assertTrue(raw is None or pd.Timestamp(_NAN_BAR_DAY) not in raw.index)
        dropped = [m for m in logs.output if "四本値" in m]
        self.assertEqual(len(dropped), 1)
        self.assertIn("jp/1570", dropped[0])
        self.assertIn(_NAN_BAR_DAY, dropped[0])
        # 差分が空になったので、今の「差分データなし」の道（営業日の足の欠けの控え）に乗る
        self.assertIn(("jp", "1570"), {(lag.market, lag.symbol) for lag in self._lags()})

    def test_complete_bars_keep_previous_behavior(self, mock_from_db, mock_get_data, *_mocks):
        """四本値のそろった差分は今までどおり足して保存の足に入る"""
        fresh = _bars(_NAN_BAR_DAY, periods=81).iloc[-1:]
        result = self._fetch(mock_from_db, mock_get_data, fresh)

        self.assertIsNotNone(result)
        _market, _symbol, data, raw, _quality = result
        self.assertEqual(data.index.max(), pd.Timestamp(_NAN_BAR_DAY))
        self.assertEqual(list(raw.index), [pd.Timestamp(_NAN_BAR_DAY)])

    def test_raw_bars_save_without_key_error(self, mock_from_db, mock_get_data, *_mocks):
        """返った保存の足を save_raw_ohlcv に渡しても KeyError で落ちない"""
        result = self._fetch(mock_from_db, mock_get_data, _nan_ohlc_bar())
        raw = result[3]
        if raw is None or raw.empty:
            return
        written = []

        def _fake_bulk_upsert(_con, _table, df, key_cols, columns):
            written.extend(_prepare_rows(df, columns))

        with (
            patch(
                "src.utils.db.market_data._db_connection",
                return_value=contextlib.nullcontext(MagicMock()),
            ),
            patch("src.utils.db.market_data.bulk_upsert", side_effect=_fake_bulk_upsert),
        ):
            save_raw_ohlcv("jp", "1570", raw)
        self.assertEqual(len(written), len(raw))

    @staticmethod
    def _lags():
        return stale_bar_lag.take_stale_bar_lags()


class TestDropNanOhlcBars(unittest.TestCase):
    """drop_nan_ohlc_bars 単体"""

    def setUp(self):
        from src.market_data.bar_close import drop_nan_ohlc_bars

        self.drop = drop_nan_ohlc_bars

    def test_drops_rows_with_any_missing_price(self):
        bars = _bars("2026-12-09", periods=3)
        bars.loc[bars.index[1], "High"] = np.nan
        with self.assertLogs("src.market_data.bar_close", level="WARNING") as logs:
            out = self.drop(bars, "jp", "1570")
        self.assertEqual(len(out), 2)
        self.assertNotIn(bars.index[1], out.index)
        self.assertEqual(len(logs.output), 1)
        self.assertIn(bars.index[1].strftime("%Y-%m-%d"), logs.output[0])
        self.assertIn("jp/1570", logs.output[0])

    def test_complete_bars_are_returned_unchanged(self):
        bars = _bars("2026-12-09", periods=3)
        out = self.drop(bars, "jp", "1570")
        pd.testing.assert_frame_equal(out, bars)

    def test_none_and_empty_pass_through(self):
        self.assertIsNone(self.drop(None, "jp", "1570"))
        empty = pd.DataFrame()
        self.assertIs(self.drop(empty, "jp", "1570"), empty)
