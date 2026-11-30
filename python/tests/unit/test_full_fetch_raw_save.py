"""DB に足の無い銘柄の全取得の道で、取った足を保存する・呼び出し元に任せるテスト（#2345）"""

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pandas as pd
from tests.unit.macro_frames_stub import additional_macro_frame, cross_asset_frame

from src.market_data.pipeline import fetch_stock_data_with_features

_P = "src.market_data.pipeline"
_START, _END = "2026-07-01", "2026-10-22"


def _bars() -> pd.DataFrame:
    dates = pd.bdate_range(_START, _END)
    n = len(dates)
    return pd.DataFrame(
        {
            "Open": np.linspace(100, 120, n),
            "High": np.linspace(101, 121, n),
            "Low": np.linspace(99, 119, n),
            "Close": np.linspace(100, 120, n),
            "Volume": np.linspace(1_000_000.0, 1_100_000.0, n),
        },
        index=dates,
    )


def _run(bars, defer, save_error=None):
    """DB に足が無い状態で日次の取得を動かし、(結果, 保存の呼び出し) を返す"""
    with ExitStack() as stack:
        stack.enter_context(patch(f"{_P}.resolve_article", return_value=None))
        stack.enter_context(patch(f"{_P}.fetch_pageview_features", return_value=None))
        stack.enter_context(patch(f"{_P}.fetch_news_sentiment_with_llm", return_value=None))
        stack.enter_context(
            patch(f"{_P}.fetch_additional_macro_features", side_effect=additional_macro_frame)
        )
        stack.enter_context(
            patch(f"{_P}.fetch_cross_asset_features", side_effect=cross_asset_frame)
        )
        stack.enter_context(patch(f"{_P}.should_fetch_fresh_data", return_value=True))
        stack.enter_context(patch(f"{_P}.drop_unclosed_bars", side_effect=lambda df, _m: df))
        stack.enter_context(patch(f"{_P}.get_raw_ohlcv_from_db", return_value=None))
        stack.enter_context(patch(f"{_P}.get_stock_data", return_value=bars))
        mock_save = stack.enter_context(patch(f"{_P}.save_raw_ohlcv", side_effect=save_error))
        result = fetch_stock_data_with_features(
            "us", "AAPL", start_date=_START, end_date=_END, defer_raw_save=defer
        )
    return result, mock_save


def test_full_fetch_saves_once_when_not_deferred():
    bars = _bars()
    result, mock_save = _run(bars, defer=False)

    mock_save.assert_called_once()
    market, symbol, saved = mock_save.call_args.args
    assert (market, symbol) == ("us", "AAPL")
    pd.testing.assert_frame_equal(saved, bars)
    assert result is not None
    assert result[:2] == ("us", "AAPL")
    assert result[2] is not None and not result[2].empty
    assert result[3] is None


def test_full_fetch_save_error_still_returns_tuple():
    result, mock_save = _run(_bars(), defer=False, save_error=RuntimeError("db down"))

    mock_save.assert_called_once()
    assert result is not None
    assert len(result) == 5
    assert result[:2] == ("us", "AAPL")
    assert result[2] is not None and not result[2].empty
    assert result[3] is None


def test_full_fetch_defers_bars_to_caller():
    bars = _bars()
    result, mock_save = _run(bars, defer=True)

    mock_save.assert_not_called()
    assert result is not None
    pd.testing.assert_frame_equal(result[3], bars)
    assert result[2] is not None and not result[2].empty
