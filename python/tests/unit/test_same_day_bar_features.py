"""行の日 t の足（lag0）を特徴量に入れ、先の日の値は入れないことのテスト（#2199）"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from tests.unit.test_unified_predict_latest_row import _fetch_features, _make_ohlcv

from src.domain.feature_names import is_same_day_feature
from src.market_data.technical import (
    SAME_DAY_FEATURE_COLUMNS,
    add_technical_indicators,
    create_basic_lag_features,
)

_PERIODS = 60
_CALENDAR_COLUMNS = {"day_of_week", "month", "is_month_end"}
_NOT_OWN_BAR_PREFIXES = (
    "vix_",
    "usdjpy",
    "tnx_",
    "sp500_",
    "dxy_",
    "gold_",
    "sentiment_",
    "news_count",
    "pageview",
    "wiki",
    "is_earnings_season",
    "is_fomc_week",
)


def _bump_bar(ohlcv: pd.DataFrame, position: int) -> pd.DataFrame:
    bumped = ohlcv.copy()
    for col in ("Open", "High", "Low", "Close"):
        bumped.iloc[position, bumped.columns.get_loc(col)] *= 1.1
    bumped.iloc[position, bumped.columns.get_loc("Volume")] *= 3.0
    return bumped


def _features(data: pd.DataFrame) -> pd.DataFrame:
    return data.drop(columns=["market", "symbol", "y"])


@pytest.fixture(scope="module")
def base() -> tuple[pd.DataFrame, pd.DataFrame]:
    ohlcv = _make_ohlcv(_PERIODS)
    return ohlcv, _fetch_features(ohlcv)


class TestSameDayBar:
    # 40〜46 は 2023-02-27〜03-07 で、月の締め（02-28）と週の締め（03-03）をまたぐ。
    # 最後は予想の最新の行
    @pytest.mark.parametrize("position", [*range(40, 47), _PERIODS - 1])
    def test_row_sees_its_own_bar_and_never_a_later_bar(self, base, position):
        ohlcv, data = base
        changed = _fetch_features(_bump_bar(ohlcv, position))
        day = ohlcv.index[position]

        # 行 t の特徴量は t の足で変わる
        before, after = _features(data).loc[day], _features(changed).loc[day]
        assert after["Close_lag0"] == pytest.approx(before["Close_lag0"] * 1.1)
        for name in ("Volume_lag0", "rsi_lag0", "ema_fast_lag0", "atr_lag0"):
            assert after[name] != before[name]
        # 週足・月足の値は締めの日の行で初めて変わり、その前は前の週・月の値のまま
        for name, closes_today in (
            ("weekly_close_vs_ema_fast_lag0", day.dayofweek == 4),
            ("monthly_close_vs_ema_fast_lag0", day.is_month_end),
        ):
            assert (after[name] != before[name]) == closes_today

        # t より前の行は、t の足を変えても1列も変わらない
        earlier = data.index < day
        pd.testing.assert_frame_equal(
            _features(data)[earlier], _features(changed)[earlier], check_exact=True
        )

    def test_latest_row_holds_last_close(self, base):
        ohlcv, data = base
        assert data.index[-1] == ohlcv.index[-1]
        assert data["Close_lag0"].iloc[-1] == ohlcv["Close"].iloc[-1]
        assert data["Close_lag1"].iloc[-1] == ohlcv["Close"].iloc[-2]

    def test_target_is_still_next_day_return(self, base):
        ohlcv, data = base
        expected = (ohlcv["Close"].shift(-1) / ohlcv["Close"] - 1).reindex(data.index)
        pd.testing.assert_series_equal(data["y"], expected, check_names=False, check_freq=False)


class TestOnlyOwnBarColumns:
    def test_lag0_columns_are_exactly_the_own_bar_columns(self, base):
        _, data = base
        lag0 = {c for c in data.columns if is_same_day_feature(c)}
        assert lag0 == {f"{c}_lag0" for c in SAME_DAY_FEATURE_COLUMNS}

    def test_market_sentiment_pageview_columns_stay_lagged(self, base):
        _, data = base
        others = {
            c[: -len("_lag1")]
            for c in data.columns
            if c.endswith("_lag1") and c[: -len("_lag1")] not in SAME_DAY_FEATURE_COLUMNS
        }
        for expected in ("vix_close", "sp500_close", "gold_close", "sentiment_score"):
            assert expected in others
        assert any("pageview" in c for c in others)
        for col in others:
            assert f"{col}_lag0" not in data.columns
        assert not [c for c in SAME_DAY_FEATURE_COLUMNS if c.startswith(_NOT_OWN_BAR_PREFIXES)]

    def test_allowlist_covers_indicators_made_from_own_bar(self):
        made = set(add_technical_indicators(_make_ohlcv(_PERIODS)).columns)
        assert made - _CALENDAR_COLUMNS == set(SAME_DAY_FEATURE_COLUMNS)

    def test_default_call_adds_no_lag0(self):
        ohlcv = _make_ohlcv(30)
        X_default, y_default = create_basic_lag_features(ohlcv, n_lags=3)
        X, y = create_basic_lag_features(ohlcv, n_lags=3, same_day_cols=["Close", "missing"])
        assert not [c for c in X_default.columns if is_same_day_feature(c)]
        assert list(X.columns) == [*X_default.columns, "Close_lag0"]
        pd.testing.assert_frame_equal(X[X_default.columns], X_default)
        pd.testing.assert_series_equal(y, y_default)


class TestReaders:
    def test_model_trained_without_lag0_predicts_the_same(self, base):
        """今の本番のモデルは保存した特徴量の名前だけを読むので、列が増えても値は同じ"""
        from src.prediction.unified_ensemble import ensemble_diff_ratio, feature_row

        _, data = base
        stored = data.drop(columns=["market", "symbol"])
        old = stored.drop(columns=[c for c in stored.columns if is_same_day_feature(c)])
        train = old[old["y"].notna()]
        estimator = LinearRegression().fit(train.drop(columns=["y"]), train["y"])
        model = SimpleNamespace(
            model=estimator, predict=lambda X: pd.Series(estimator.predict(X), index=X.index)
        )

        outcomes = [
            ensemble_diff_ratio(
                feature_row(frame, -1, "us"),
                100.0,
                "us",
                "AAPL",
                1,
                [("UnifiedStockXGBoost", model)],
                weights_fn=lambda _m, _s, names: [1.0] * len(names),
            )
            for frame in (old, stored)
        ]

        assert outcomes[0] is not None
        assert outcomes[0].diff_ratio_raw != 0.0
        assert outcomes[0] == outcomes[1]
        assert outcomes[1].zero_filled == []

    def test_unified_training_uses_lag0(self, base):
        from src.prediction.unified_model_pipeline import prepare_unified_features

        _, data = base
        with patch(
            "src.prediction.unified_model_pipeline.load_excluded_features", return_value=set()
        ):
            X, y = prepare_unified_features(data.copy())
        assert "Close_lag0" in X.columns
        assert len(X) == len(data) - 1
        assert np.isfinite(y).all()

    def test_symbol_model_training_drops_lag0(self, base):
        """銘柄別の予想は lag0 を作らないので、学習の側でも外す"""
        from src.prediction.training_pipeline import _features as target

        _, data = base
        stored = data.drop(columns=["market", "symbol"])
        with (
            patch.object(target, "load_stock_features", return_value=stored),
            patch.object(target, "_mask_earnings_rows", side_effect=lambda df, m, s: df),
            patch.object(target, "load_excluded_features", return_value=set()),
        ):
            result = target.load_features_for_training("us", "AAPL", horizon=1)
        assert result.status == "success"
        assert "Close_lag1" in result.X.columns
        assert not [c for c in result.X.columns if is_same_day_feature(c)]

    def test_backtest_file_source_drops_lag0(self, base):
        """バックテストの約定の道に当日の値を入れない"""
        from src.backtest.pipeline.features import load_features

        _, data = base
        stored = data.drop(columns=["market", "symbol"]).rename_axis("date").reset_index()
        with (
            patch("src.utils.db.load_stock_features", return_value=stored),
            patch("src.market_data.loader.get_raw_ohlcv_from_db", return_value=None),
        ):
            df = load_features("us", "AAPL", "file")
        assert "Close_lag1" in df.columns
        assert not [c for c in df.columns if is_same_day_feature(c)]
