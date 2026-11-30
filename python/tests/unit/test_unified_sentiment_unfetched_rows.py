"""センチメントを取っていない期間の足を、ニュースの無い日の0として学習に入れない（#2350）。

センチメントの表は直近 SENTIMENT_LOOKBACK_DAYS 日しか取らないのに、足の窓はそれより長い。
add_sentiment_features は表の外の足を0で埋めるので、学習の行のほとんどが「取っていない0」になり、
予想の最新の行だけが本当の値を持つ。取れる窓が学習の窓より短いあいだは列を学習の X に入れない。
"""

from unittest.mock import patch

import pandas as pd
import pytest

from config.settings import SENTIMENT_LOOKBACK_DAYS
from src.domain.sentiment_sources import is_sentiment_feature
from src.market_data.sentiment_features import add_sentiment_features
from src.prediction.unified_model_pipeline import prepare_unified_features

_BASES = ("sentiment_score", "sentiment_ma5", "sentiment_momentum", "news_count")


def _frame(n_days: int) -> pd.DataFrame:
    """n_days 本の jp の足と、直近3日だけに値のあるセンチメントの表から作った特徴量の表。"""
    idx = pd.bdate_range(end="2026-11-27", periods=n_days)
    bars = pd.DataFrame({"Close": [float(i + 1) for i in range(n_days)]}, index=idx)
    sentiment = pd.DataFrame(
        {"sentiment_score": [0.5, -0.4, 0.8], "news_count": [2, 1, 3]}, index=idx[-3:]
    )
    feat = add_sentiment_features(bars, sentiment_df=sentiment)
    out = pd.DataFrame(
        {
            "market": "jp",
            "symbol": "7203",
            "date": idx,
            "Close": feat["Close"].to_numpy(),
            "y": [0.01] * n_days,
        }
    )
    for base in _BASES:
        for lag in range(1, 11):
            out[f"{base}_lag{lag}"] = feat[base].shift(lag).fillna(0.0).to_numpy()
    return out


@pytest.fixture(autouse=True)
def _jp_key_and_no_exclusions(monkeypatch):
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    monkeypatch.setenv("EDINET_API_KEY", "dummy")
    with patch("src.prediction.unified_model_pipeline.load_excluded_features", return_value=[]):
        yield


def test_unfetched_rows_are_zero_filled_by_add_sentiment_features():
    """前提: 表の外の足は0で埋まる（取得の窓とスコアの付け方はこの Issue で変えない）。"""
    df = _frame(120)
    assert (df["sentiment_score_lag1"].iloc[:-4] == 0.0).all()
    assert df["sentiment_score_lag1"].iloc[-1] != 0.0


def test_sentiment_columns_not_in_X_when_bars_span_longer_than_lookback():
    df = _frame(120)
    span = df["date"].max() - df["date"].min()
    assert span > pd.Timedelta(days=SENTIMENT_LOOKBACK_DAYS)

    X, y = prepare_unified_features(df)

    assert [c for c in X.columns if is_sentiment_feature(c)] == []
    assert "Close" in X.columns
    assert len(X) == len(y) == len(df)


def test_sentiment_columns_kept_when_bars_fit_in_lookback():
    df = _frame(10)
    span = df["date"].max() - df["date"].min()
    assert span <= pd.Timedelta(days=SENTIMENT_LOOKBACK_DAYS)

    X, _ = prepare_unified_features(df)

    assert all(f"{b}_lag{i}" in X.columns for b in _BASES for i in range(1, 11))
