"""全期間を取り直した回の週足・月足の暖めの足のテスト（#3243）。

defer_raw_save=True の回は取り直した足がまだ DB に無いため、暖めの足は DB の
分割前の足ではなく、手元の取り直した足のうち窓より前の分から取る。
取り直していない回は今までどおり DB から読む。
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from tests.unit.macro_frames_stub import additional_macro_frame, cross_asset_frame

from src.market_data import technical
from src.market_data.pipeline import fetch_stock_data_with_features

_P = "src.market_data.pipeline."
_START = "2026-01-05"
_END = "2026-10-22"


def _bars(start: str, end: str, scale: float = 1.0) -> pd.DataFrame:
    dates = pd.bdate_range(start, end)
    n = len(dates)
    close = np.linspace(100, 120, n) * scale
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": np.full(n, 3000),
        },
        index=dates,
    )


def _run(path: str):
    """
    path="split": 差分取得で分割の比に当たり、全期間を取り直す（#817 の道）
    path="step": DB の足に前日比が極端な足があり、全期間を取り直す（#1386 の道）
    path="diff": 取り直さない差分取得
    """
    # DB の窓より前の足は分割前（2倍の値段）、取り直した足は調整済み
    db_old = _bars("2024-01-01", "2026-01-02", scale=2.0)
    db_window = _bars(_START, "2026-10-21")
    refetched = _bars("2024-01-01", "2026-10-22")

    def _db(market, symbol, start, end):
        if pd.Timestamp(end) < pd.Timestamp(_START):
            return db_old
        return db_window

    captured: dict = {}
    real_add = technical.add_technical_indicators

    def _spy_add(df, *args, **kwargs):
        captured["warmup"] = kwargs.get("warmup")
        return real_add(df, *args, **kwargs)

    with (
        patch(
            "src.market_data.bar_close._utcnow", return_value=pd.Timestamp("2026-10-23", tz="UTC")
        ),
        patch(_P + "get_raw_ohlcv_from_db", side_effect=_db) as mock_db,
        patch(_P + "should_fetch_fresh_data", return_value=path != "step"),
        patch(_P + "get_stock_data", return_value=_bars("2026-10-15", "2026-10-22")),
        patch(_P + "overlap_close_mismatch", return_value=None),
        patch(_P + "stock_split_ratios", return_value=[2.0] if path == "split" else []),
        patch(
            _P + "find_price_steps",
            return_value=[("2026-08-03", 2.0)] if path == "step" else [],
        ),
        patch(_P + "split_residual_steps", return_value=[]),
        patch(_P + "backfill_old_bars", return_value=None),
        patch(_P + "refetch_full_history", return_value=refetched) as mock_refetch,
        patch(_P + "add_technical_indicators", side_effect=_spy_add),
        patch(_P + "fetch_cross_asset_features", side_effect=cross_asset_frame),
        patch(_P + "fetch_additional_macro_features", side_effect=additional_macro_frame),
        patch(_P + "fetch_news_sentiment_with_llm", return_value=None),
        patch(_P + "fetch_pageview_features", return_value=None),
        patch(_P + "resolve_article", return_value=None),
    ):
        result = fetch_stock_data_with_features(
            market="jp", symbol="7203", start_date=_START, end_date=_END, defer_raw_save=True
        )
    return result, captured["warmup"], mock_db, mock_refetch, refetched


def _warm_reads(mock_db) -> list:
    return [c for c in mock_db.call_args_list if pd.Timestamp(c.args[3]) < pd.Timestamp(_START)]


@pytest.mark.parametrize("path", ["split", "step"])
def test_refetched_run_warms_with_refetched_bars_before_window(path):
    result, warmup, mock_db, mock_refetch, refetched = _run(path)

    assert mock_refetch.call_count == 1
    assert result is not None and result[2] is not None
    # DB の分割前の足を暖めに読まない
    assert _warm_reads(mock_db) == []
    expected = refetched[refetched.index < pd.Timestamp(_START)]
    assert warmup is not None
    assert list(warmup.index) == list(expected.index)
    assert warmup["Close"].tolist() == expected["Close"].tolist()


def test_not_refetched_run_reads_warmup_from_db():
    result, warmup, mock_db, mock_refetch, _ = _run("diff")

    assert mock_refetch.call_count == 0
    assert result is not None and result[2] is not None
    reads = _warm_reads(mock_db)
    assert len(reads) == 1
    assert reads[0].args[:3] == ("jp", "7203", "2021-01-06")
    assert reads[0].args[3] == "2026-01-04"
    # DB の暖めの足は分割前（2倍）のままで、窓の最初の足との間に段差があるため使わない（#3252）
    assert warmup is not None and warmup.empty


def test_refetched_warmup_is_limited_to_five_years():
    from src.market_data.pipeline import _warmup_bars

    df = _bars(_START, "2026-02-27")
    full = _bars("2019-01-01", "2026-02-27")
    with patch(_P + "get_raw_ohlcv_from_db") as db:
        got = _warmup_bars("jp", "7203", df, full)
    db.assert_not_called()
    assert got is not None
    assert got.index.min() >= pd.Timestamp("2021-01-06")
    assert got.index.max() < pd.Timestamp(_START)
    assert got.index.max() == pd.Timestamp("2026-01-02")
