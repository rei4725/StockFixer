"""全期間を取った回も、分割の記録の無い段差では銘柄を外さないテスト（#3220）"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from tests.unit.macro_frames_stub import additional_macro_frame, cross_asset_frame

from src.market_data.pipeline import fetch_stock_data_with_features

_P = "src.market_data.pipeline"
_PRICE_COLS = ("Open", "High", "Low", "Close")
_WINDOW_START = "2023-01-01"
_END = "2023-03-07"
# 窓の中の本当の値動きの段差の日。最新の足から遠く、記録待ちの分割とはみなさない
_STEP_DAY = "2023-01-20"
_STEP_RATIO = 0.45


def _bars_with_step() -> pd.DataFrame:
    """窓より前から窓の終わりまでの足。_STEP_DAY から値段が _STEP_RATIO 倍になる"""
    dates = pd.date_range("2022-10-01", _END, freq="D")
    n = len(dates)
    df = pd.DataFrame(
        {
            "Open": np.linspace(100, 120, n),
            "High": np.linspace(101, 121, n),
            "Low": np.linspace(99, 119, n),
            "Close": np.linspace(100, 120, n),
            "Volume": np.full(n, 3000),
        },
        index=dates,
    )
    for col in _PRICE_COLS:
        df.loc[_STEP_DAY:, col] *= _STEP_RATIO
    df["Dividends"] = 0.0
    df["Stock Splits"] = 0.0
    return df


class _FakeRawStore:
    """market_data_raw の差し替え。(ts) の UPSERT と期間の読み出しだけを持つ"""

    def __init__(self, bars):
        self.bars = bars.copy() if bars is not None else None

    def load(self, _market, _symbol, start_date=None, end_date=None, _timeframe="1d"):
        if self.bars is None:
            return None
        out = self.bars
        if start_date is not None:
            out = out[out.index >= pd.Timestamp(start_date)]
        if end_date is not None:
            out = out[out.index <= pd.Timestamp(end_date)]
        return None if out.empty else out.copy()

    def save(self, _market, _symbol, df: pd.DataFrame) -> None:
        cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
        new = df[cols]
        merged = new if self.bars is None else pd.concat([self.bars, new])
        self.bars = merged[~merged.index.duplicated(keep="last")].sort_index()


def _yf(bars: pd.DataFrame):
    def _fetch(_market, _ticker, start, end):
        return bars.loc[pd.Timestamp(start) : pd.Timestamp(end)].copy()

    return _fetch


def _db_bars_with_mismatch(yf_bars: pd.DataFrame) -> pd.DataFrame:
    """DB の足は 2023-03-01 まで、終値が取った足より1割ずれる（配当の調整のずれの形）"""
    db = yf_bars.loc[:"2023-03-01", ["Open", "High", "Low", "Close", "Volume"]].copy()
    for col in _PRICE_COLS:
        db[col] *= 1.10
    return db


@patch(f"{_P}.resolve_article", return_value=None)
@patch(f"{_P}.fetch_pageview_features", return_value=None)
@patch(f"{_P}.fetch_news_sentiment_with_llm", return_value=None)
@patch(f"{_P}.fetch_additional_macro_features", side_effect=additional_macro_frame)
@patch(f"{_P}.fetch_cross_asset_features", side_effect=cross_asset_frame)
@patch(f"{_P}.should_fetch_fresh_data", return_value=True)
class TestFullFetchSplitResidual(unittest.TestCase):
    def _run(self, store: _FakeRawStore, yf_bars: pd.DataFrame):
        with (
            patch(f"{_P}.get_raw_ohlcv_from_db", side_effect=store.load),
            patch(f"{_P}.save_raw_ohlcv", side_effect=store.save),
            patch(f"{_P}.get_stock_data", side_effect=_yf(yf_bars)),
        ):
            return fetch_stock_data_with_features(
                market="jp", symbol="3350", start_date=_WINDOW_START, end_date=_END
            )

    def _assert_kept(self, result):
        self.assertIsNotNone(result)
        _m, _s, data, _raw, quality = result
        self.assertIsNotNone(data)
        self.assertFalse(data.empty)
        codes = [i.check for i in quality.issues] if quality is not None else []
        self.assertNotIn("price_step", codes)

    def _assert_dropped(self, result):
        self.assertIsNotNone(result)
        _m, _s, data, _raw, quality = result
        self.assertIsNone(data)
        self.assertIn("price_step", [i.check for i in quality.issues])

    def test_first_fetch_real_step_builds_features(self, *_mocks):
        """初めて取る銘柄で、分割の記録の無い段差は特徴量を作る"""
        result = self._run(_FakeRawStore(None), _bars_with_step())
        self._assert_kept(result)

    def test_first_fetch_step_near_split_record_is_dropped(self, *_mocks):
        """初めて取る銘柄で、近い日に分割の記録がある段差は今までどおり外す"""
        yf_bars = _bars_with_step()
        yf_bars.loc[_STEP_DAY, "Stock Splits"] = 2.0
        result = self._run(_FakeRawStore(None), yf_bars)
        self._assert_dropped(result)

    def test_mismatch_refetch_real_step_builds_features(self, *_mocks):
        """終値のずれで取り直し、分割の記録の無い段差は特徴量を作る"""
        yf_bars = _bars_with_step()
        result = self._run(_FakeRawStore(_db_bars_with_mismatch(yf_bars)), yf_bars)
        self._assert_kept(result)

    def test_mismatch_refetch_step_near_split_record_is_dropped(self, *_mocks):
        """終値のずれで取り直し、近い日に分割の記録がある段差は今までどおり外す"""
        yf_bars = _bars_with_step()
        yf_bars.loc[_STEP_DAY, "Stock Splits"] = 2.0
        result = self._run(_FakeRawStore(_db_bars_with_mismatch(yf_bars)), yf_bars)
        self._assert_dropped(result)


if __name__ == "__main__":
    unittest.main()
