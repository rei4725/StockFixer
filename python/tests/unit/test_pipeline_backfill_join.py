"""日次の取得の道で、埋め戻した古い足を保存の足に足すつなぎのテスト（#2684）

conftest の autouse の fixture は pipeline の backfill_old_bars を空にしている。
ここではテストの中で古い足を返す差し替えに置き直し、pipeline.py の差分の取得の道が
古い足を保存の足（raw）の前につなぎ、特徴量の data には混ぜないことを確かめる。
埋め戻しそのものは test_raw_history_backfill.py で確かめる。
"""

import glob
import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from tests.unit.macro_frames_stub import additional_macro_frame, cross_asset_frame

import src.utils.data_path_utils as path_utils
import src.utils.db as db_module
from src.market_data.pipeline import fetch_stock_data_with_features

_BACKFILL = "src.market_data.pipeline.backfill_old_bars"


def _make_ohlcv(start: str, periods: int, base: float) -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods, freq="D")
    return pd.DataFrame(
        {
            "Open": np.linspace(base, base + 20, periods),
            "High": np.linspace(base + 1, base + 21, periods),
            "Low": np.linspace(base - 1, base + 19, periods),
            "Close": np.linspace(base, base + 20, periods),
            "Volume": np.arange(1000, 1000 + periods),
        },
        index=dates,
    )


@patch("src.market_data.pipeline.fetch_pageview_features", return_value=None)
@patch("src.market_data.pipeline.fetch_news_sentiment_with_llm", return_value=None)
@patch(
    "src.market_data.pipeline.fetch_additional_macro_features",
    side_effect=additional_macro_frame,
)
@patch("src.market_data.pipeline.fetch_cross_asset_features", side_effect=cross_asset_frame)
@patch("src.market_data.pipeline.get_stock_data")
@patch("src.market_data.pipeline.should_fetch_fresh_data", return_value=True)
@patch("src.market_data.pipeline.get_raw_ohlcv_from_db")
class TestBackfillJoinInFetch(unittest.TestCase):
    """fetch_stock_data_with_features の backfill_old_bars の呼び出しとつなぎ"""

    def setUp(self):
        db_module.close_connection()
        self.tmp_dir = tempfile.mkdtemp()
        self.tmp_db = os.path.join(self.tmp_dir, "test.duckdb")
        self._orig_get_db_path = path_utils.get_db_path
        path_utils.get_db_path = lambda: self.tmp_db
        db_module.get_db_path = lambda: self.tmp_db
        db_module._tables_initialized = False
        no_article = patch("src.market_data.pipeline.resolve_article", return_value=None)
        no_article.start()
        self.addCleanup(no_article.stop)
        # 66 本の足のうち、前の 60 本を DB の足、後ろの 6 本を差分の足にする
        self.ohlcv = _make_ohlcv("2023-01-01", 66, 100.0)
        # 窓（2023-01-01 から）より前の古い足
        self.old_bars = _make_ohlcv("2022-11-01", 30, 80.0)

    def tearDown(self):
        db_module.close_connection()
        path_utils.get_db_path = self._orig_get_db_path
        db_module.get_db_path = self._orig_get_db_path
        for path in glob.glob(self.tmp_db + "*"):
            if os.path.exists(path):
                os.remove(path)
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _fetch(self, end_date: str):
        return fetch_stock_data_with_features(
            market="us",
            symbol="AAPL",
            start_date="2023-01-01",
            end_date=end_date,
            defer_raw_save=True,
        )

    def test_diff_bars_join_after_old_bars_and_data_unchanged(self, mock_from_db, *mocks):
        """差分の足があるとき、raw は古い足 → 差分の足の順になり、data の行の範囲は変わらない"""
        mock_get_data = mocks[1]
        mock_from_db.return_value = self.ohlcv.iloc[:60]
        fresh = self.ohlcv.iloc[60:]
        mock_get_data.return_value = fresh

        # 埋め戻しが無いとき（conftest の差し替えのまま）の data を先に取る
        baseline = self._fetch("2023-03-07")
        self.assertIsNotNone(baseline)
        _m, _s, base_data, base_raw, _q = baseline
        pd.testing.assert_index_equal(base_raw.index, fresh.index)

        backfill = MagicMock(return_value=self.old_bars)
        with patch(_BACKFILL, backfill):
            result = self._fetch("2023-03-07")

        self.assertIsNotNone(result)
        _m, _s, data, raw, _q = result
        backfill.assert_called_once()
        self.assertEqual(backfill.call_args.args[:4], ("us", "AAPL", "AAPL", "2023-01-01"))
        # 保存の足は古い足のあとに差分の足がつながる
        expected_index = self.old_bars.index.append(fresh.index)
        pd.testing.assert_index_equal(raw.index, expected_index)
        pd.testing.assert_series_equal(
            raw["Close"].iloc[: len(self.old_bars)], self.old_bars["Close"], check_freq=False
        )
        pd.testing.assert_series_equal(
            raw["Close"].iloc[len(self.old_bars) :], fresh["Close"], check_freq=False
        )
        # 特徴量の窓に古い足は混ざらない
        pd.testing.assert_index_equal(data.index, base_data.index)
        self.assertGreaterEqual(data.index.min(), pd.Timestamp("2023-01-01"))

    def test_empty_diff_returns_old_bars_only(self, mock_from_db, *mocks):
        """差分の足が空のとき、raw は古い足だけになる"""
        mock_get_data = mocks[1]
        db_bars = self.ohlcv.iloc[:60]
        mock_from_db.return_value = db_bars
        # DB の直近の足と重なる足だけが返り、DB の最新より後の足は無い
        mock_get_data.return_value = db_bars.iloc[55:]

        backfill = MagicMock(return_value=self.old_bars)
        with patch(_BACKFILL, backfill):
            result = self._fetch("2023-03-02")

        self.assertIsNotNone(result)
        _m, _s, data, raw, _q = result
        backfill.assert_called_once()
        pd.testing.assert_frame_equal(raw, self.old_bars)
        self.assertGreaterEqual(data.index.min(), pd.Timestamp("2023-01-01"))

    def test_first_fetch_without_db_bars_skips_backfill(self, mock_from_db, *mocks):
        """DB に足が無い初めての取得の道では backfill_old_bars を呼ばない"""
        mock_get_data = mocks[1]
        mock_from_db.return_value = None
        mock_get_data.return_value = self.ohlcv.iloc[:60]

        backfill = MagicMock(return_value=self.old_bars)
        with patch(_BACKFILL, backfill):
            result = self._fetch("2023-03-01")

        self.assertIsNotNone(result)
        _m, _s, _data, raw, _q = result
        backfill.assert_not_called()
        pd.testing.assert_index_equal(raw.index, self.ohlcv.index[:60])

    def test_old_bars_with_nan_ohlc_rows_are_dropped_before_save(self, mock_from_db, *mocks):
        """埋め戻しの足の四本値の欠けた行は save_raw_ohlcv に渡らず、WARNING が出る（#3042）"""
        mock_get_data = mocks[1]
        mock_from_db.return_value = self.ohlcv.iloc[:60]
        fresh = self.ohlcv.iloc[60:]
        mock_get_data.return_value = fresh
        old_bars = self.old_bars.copy()
        nan_day = old_bars.index[5]
        old_bars.loc[nan_day, ["Open", "High", "Low", "Close"]] = np.nan
        partial_day = old_bars.index[10]
        old_bars.loc[partial_day, "Low"] = np.nan

        save = MagicMock()
        with (
            patch(_BACKFILL, MagicMock(return_value=old_bars)),
            patch("src.market_data.pipeline.save_raw_ohlcv", save),
            self.assertLogs("src.market_data", level="WARNING") as logs,
        ):
            result = fetch_stock_data_with_features(
                market="us",
                symbol="AAPL",
                start_date="2023-01-01",
                end_date="2023-03-07",
                defer_raw_save=False,
            )

        self.assertIsNotNone(result)
        save.assert_called_once()
        saved = save.call_args.args[2]
        self.assertNotIn(nan_day, saved.index)
        self.assertNotIn(partial_day, saved.index)
        self.assertEqual(len(saved), len(old_bars) - 2 + len(fresh))
        self.assertFalse(saved[["Open", "High", "Low", "Close"]].isna().any().any())
        dropped = [m for m in logs.output if "四本値" in m and "us/AAPL" in m]
        self.assertEqual(len(dropped), 1)
        self.assertIn(nan_day.strftime("%Y-%m-%d"), dropped[0])
        self.assertIn(partial_day.strftime("%Y-%m-%d"), dropped[0])

    def test_all_nan_old_bars_are_treated_as_no_backfill(self, mock_from_db, *mocks):
        """埋め戻しの足が全部四本値の欠けた行なら、埋め戻す足なしと同じで保存は落ちない（#3042）"""
        mock_get_data = mocks[1]
        db_bars = self.ohlcv.iloc[:60]
        mock_from_db.return_value = db_bars
        # 差分の足は無く、保存の足は埋め戻しの足だけになる形
        mock_get_data.return_value = db_bars.iloc[55:]
        old_bars = self.old_bars.copy()
        old_bars[["Open", "High", "Low", "Close"]] = np.nan

        with (
            patch(_BACKFILL, MagicMock(return_value=old_bars)),
            self.assertLogs("src.market_data", level="WARNING") as logs,
        ):
            result = fetch_stock_data_with_features(
                market="us",
                symbol="AAPL",
                start_date="2023-01-01",
                end_date="2023-03-02",
                defer_raw_save=False,
            )

        self.assertIsNotNone(result)
        self.assertFalse([m for m in logs.output if "Raw OHLCV保存エラー" in m])
        self.assertTrue([m for m in logs.output if "四本値" in m and "us/AAPL" in m])

        with patch(_BACKFILL, MagicMock(return_value=old_bars)):
            deferred = self._fetch("2023-03-02")
        self.assertIsNotNone(deferred)
        self.assertIsNone(deferred[3])
