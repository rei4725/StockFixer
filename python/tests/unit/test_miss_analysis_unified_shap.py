"""外れ原因分析が統合モデル名で SHAP を引けることのテスト（#2934）。

shap_values には銘柄別モデル（StockXGBoostModel 等）の行しか無く、
統合モデル名 UnifiedStockXGBoost の行は無い。その形でも、統合モデルを
外れの日の行に当てて寄与を出し、原因の特徴量を返すことを確かめる。
"""

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import xgboost as xgb

from src.prediction.miss_analysis import MissCauseFeature, analyze_miss_causes

_N = 60


def _features_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-10-01", periods=_N, freq="D")
    df = pd.DataFrame(
        {
            "date": dates,
            "rsi_14": rng.normal(50, 5, _N),
            "noise": rng.normal(0, 1, _N),
        }
    )
    # 外れの日（最後の日）は rsi_14 が飛び抜けている
    df.loc[_N - 1, "rsi_14"] = 120.0
    return df


def _unified_model() -> xgb.XGBRegressor:
    df = _features_df()
    X = df[["rsi_14", "noise"]].copy()
    X["market_encoded"] = 1
    y = (df["rsi_14"] - 50) / 100
    model = xgb.XGBRegressor(n_estimators=10, max_depth=2)
    model.fit(X, y)
    return model


def _shap_only_per_symbol(market, symbol, model_name, top_n=10, bottom_n=10):
    """本番の shap_values の形: 銘柄別モデルの行だけがある。"""
    if model_name == "StockXGBoostModel":
        return pd.DataFrame(
            {"feature": ["noise"], "shap_mean": [0.1], "shap_rank": [1], "trained_at": ["x"]}
        )
    return pd.DataFrame()


class _FakeTreeExplainer:
    """木のモデルの寄与の代わり: rsi_14 の 50 からの離れを寄与とする。

    ほかのテストが sys.modules の shap を MagicMock に差し替えるので、
    本物の shap に頼らず、この形で差し込む。
    """

    def __init__(self, model):
        self.model = model

    def shap_values(self, X):
        values = np.zeros(X.shape)
        values[:, list(X.columns).index("rsi_14")] = X["rsi_14"].to_numpy() - 50
        values[:, list(X.columns).index("noise")] = 0.01
        return values


class TestUnifiedModelShap(unittest.TestCase):
    def setUp(self):
        fake_shap = types.ModuleType("shap")
        fake_shap.TreeExplainer = _FakeTreeExplainer  # type: ignore[attr-defined]
        patcher = patch.dict(sys.modules, {"shap": fake_shap})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_unified_model_name_returns_causes(self):
        features = _features_df()
        last_date = features["date"].iloc[-1].strftime("%Y%m%d")
        miss_df = pd.DataFrame(
            {"market": ["jp"], "symbol": ["7203"], "predicted_at": [f"{last_date}_120000"]}
        )
        model = _unified_model()
        with (
            patch(
                "src.prediction.miss_analysis.load_shap_latest",
                side_effect=_shap_only_per_symbol,
            ),
            patch(
                "src.prediction.miss_analysis.load_stock_features",
                return_value=features,
            ),
            patch(
                "src.prediction.miss_shap.load_unified_model",
                return_value=model,
            ),
        ):
            result = analyze_miss_causes(
                "jp", "7203", miss_df, model_name="UnifiedStockXGBoost", repeat_threshold=1
            )

        self.assertTrue(result, "統合モデル名で原因が1つも出ない")
        self.assertIsInstance(result[0], MissCauseFeature)
        self.assertEqual(result[0].feature, "rsi_14")
        self.assertEqual(result[0].shap_rank, 1)
        self.assertGreater(result[0].shap_mean, 0.0)
        self.assertEqual(result[0].miss_count, 1)

    def test_unified_model_missing_returns_empty(self):
        features = _features_df()
        last_date = features["date"].iloc[-1].strftime("%Y%m%d")
        miss_df = pd.DataFrame(
            {"market": ["jp"], "symbol": ["7203"], "predicted_at": [f"{last_date}_120000"]}
        )
        with (
            patch(
                "src.prediction.miss_analysis.load_shap_latest",
                side_effect=_shap_only_per_symbol,
            ),
            patch(
                "src.prediction.miss_analysis.load_stock_features",
                return_value=features,
            ),
            patch(
                "src.prediction.miss_shap.load_unified_model",
                side_effect=FileNotFoundError("none"),
            ),
        ):
            result = analyze_miss_causes("jp", "7203", miss_df, model_name="UnifiedStockXGBoost")
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
