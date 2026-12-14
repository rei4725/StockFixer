"""週足・月足の暖めの足を分割の比の段差で切るテスト（#3252）。

取り直しで DB の古い足が直らなかった銘柄は、暖めの区間に分割前の足が残る。
暖めの区間の中か、暖めの最後の足と窓の最初の足の間に段差（find_price_steps の線）があれば、
段差より前の暖めの足を使わない。段差の無い暖めの足は今までどおり全部使う。
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from tests.unit.macro_frames_stub import additional_macro_frame, cross_asset_frame

from src.market_data import technical
from src.market_data.pipeline import _warmup_bars, fetch_stock_data_with_features

_P = "src.market_data.pipeline."
_START = "2026-01-05"
_END = "2026-10-22"
# DB の暖めの区間のうち、この日より前は分割前（2倍の値段）の足が残っている
_STEP_DAY = "2025-06-02"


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


def _stepped_warmup() -> pd.DataFrame:
    """2024-01-01〜2026-01-02 の暖めの足。_STEP_DAY より前だけ2倍の値段で残っている。"""
    warm = _bars("2024-01-01", "2026-01-02")
    old = warm.index < pd.Timestamp(_STEP_DAY)
    warm.loc[old, ["Open", "High", "Low", "Close"]] *= 2.0
    return warm


def _run(db_warm: pd.DataFrame):
    """取り直さない差分取得の回で、add_technical_indicators に渡る暖めの足を返す。"""
    db_window = _bars(_START, "2026-10-21")

    def _db(market, symbol, start, end):
        if pd.Timestamp(end) < pd.Timestamp(_START):
            return db_warm
        return db_window

    captured: dict = {}
    real_add = technical.add_technical_indicators

    def _spy_add(df, *args, **kwargs):
        captured["warmup"] = kwargs.get("warmup")
        captured["df"] = df
        return real_add(df, *args, **kwargs)

    with (
        patch(
            "src.market_data.bar_close._utcnow", return_value=pd.Timestamp("2026-10-23", tz="UTC")
        ),
        patch(_P + "get_raw_ohlcv_from_db", side_effect=_db),
        patch(_P + "should_fetch_fresh_data", return_value=True),
        patch(_P + "get_stock_data", return_value=_bars("2026-10-15", "2026-10-22")),
        patch(_P + "overlap_close_mismatch", return_value=None),
        patch(_P + "stock_split_ratios", return_value=[]),
        patch(_P + "backfill_old_bars", return_value=None),
        patch(_P + "refetch_full_history") as mock_refetch,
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
    assert mock_refetch.call_count == 0
    return result, captured


def test_db_warmup_with_step_passes_only_bars_after_step():
    result, captured = _run(_stepped_warmup())

    assert result is not None and result[2] is not None
    warmup = captured["warmup"]
    assert warmup is not None and not warmup.empty
    assert warmup.index.min() == pd.Timestamp(_STEP_DAY)
    assert warmup.index.max() == pd.Timestamp("2026-01-02")
    expected = _stepped_warmup()
    expected = expected[expected.index >= pd.Timestamp(_STEP_DAY)]
    assert warmup["Close"].tolist() == expected["Close"].tolist()


def test_db_warmup_without_step_passes_all_bars():
    warm = _bars("2024-01-01", "2026-01-02")
    warm["Close"] = np.linspace(100, 101, len(warm))  # 窓の最初の足（100）との間にも段差が無い
    result, captured = _run(warm)

    assert result is not None and result[2] is not None
    warmup = captured["warmup"]
    assert list(warmup.index) == list(warm.index)
    assert warmup["Close"].tolist() == warm["Close"].tolist()


def test_daily_values_rows_and_columns_unchanged_by_step_cut():
    """暖めを切っても、日足の指標の値と返す行・列は暖め全体を渡したときと同じ。"""
    _, captured = _run(_stepped_warmup())
    df = captured["df"]
    full = technical.add_technical_indicators(df, warmup=_stepped_warmup())
    cut = technical.add_technical_indicators(df, warmup=captured["warmup"])

    assert list(cut.index) == list(full.index)
    assert list(cut.columns) == list(full.columns)
    daily = [c for c in full.columns if not c.startswith(("weekly_", "monthly_"))]
    pd.testing.assert_frame_equal(cut[daily], full[daily])


def test_refetched_warmup_is_also_cut_at_step():
    df = _bars(_START, "2026-02-27")
    full = pd.concat([_stepped_warmup(), df])
    with patch(_P + "get_raw_ohlcv_from_db") as db:
        got = _warmup_bars("jp", "7203", df, full)
    db.assert_not_called()
    assert got is not None
    assert got.index.min() == pd.Timestamp(_STEP_DAY)
    assert got.index.max() == pd.Timestamp("2026-01-02")


def test_step_between_warmup_and_window_drops_all_warmup():
    df = _bars(_START, "2026-02-27")
    warm = _bars("2024-01-01", "2026-01-02", scale=2.0)
    with patch(_P + "get_raw_ohlcv_from_db", return_value=warm):
        got = _warmup_bars("jp", "7203", df)
    assert got is not None and got.empty


@pytest.mark.parametrize("warm", [None, pd.DataFrame()])
def test_missing_warmup_is_returned_as_is(warm):
    from src.domain.split_steps import warmup_after_steps

    assert warmup_after_steps(warm, _bars(_START, "2026-02-27")) is warm


def test_warmup_without_step_is_returned_as_is():
    from src.domain.split_steps import warmup_after_steps

    warm = _bars("2024-01-01", "2026-01-02")
    warm["Close"] = np.linspace(100, 101, len(warm))
    assert warmup_after_steps(warm, _bars(_START, "2026-02-27")) is warm
