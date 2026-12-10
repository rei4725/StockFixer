"""miss_shap の compute_unified_miss_shap と _build_matrix を直に確かめる（#2976）。

shap は本物に頼らず、sys.modules に差し込んだ偽の TreeExplainer にする
（ほかのテストが sys.modules の shap を MagicMock に差し替えるため）。
統合モデルは src.prediction.miss_shap.load_unified_model を差し替えて渡す。
"""

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.prediction import miss_shap
from src.prediction.miss_shap import _build_matrix, compute_unified_miss_shap


class _FakeModel:
    """resolve_expected_features が feature_names_in_ から名前を引く形の偽モデル。"""

    def __init__(self, names):
        self.feature_names_in_ = np.array(names)


class _WeightExplainer:
    """列ごとの重みを寄与として返す偽の TreeExplainer。"""

    weights: dict[str, float] = {}
    as_list = False
    raise_error = False
    calls = 0

    def __init__(self, model):
        self.model = model

    def shap_values(self, X):
        type(self).calls += 1
        if self.raise_error:
            raise RuntimeError("boom")
        values = np.zeros(X.shape)
        for i, col in enumerate(X.columns):
            values[:, i] = self.weights.get(col, 0.0)
        if self.as_list:
            # 分類器の形: 先頭の要素だけが正しく、2つ目は順位を逆にする
            return [values, -values[:, ::-1] * 100]
        return values


def _miss_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "rsi-14": [60.0, 70.0],
            "noise": [0.1, 0.2],
            "vol": [1.0, 2.0],
        }
    )


_EXPECTED = ["rsi_14", "noise", "vol", "market_encoded"]


class TestComputeUnifiedMissShap(unittest.TestCase):
    def setUp(self):
        _WeightExplainer.weights = {
            "rsi_14": 3.0,
            "noise": 1.0,
            "vol": 2.0,
            "market_encoded": 9.0,
        }
        _WeightExplainer.as_list = False
        _WeightExplainer.raise_error = False
        _WeightExplainer.calls = 0
        fake_shap = types.ModuleType("shap")
        fake_shap.TreeExplainer = _WeightExplainer  # type: ignore[attr-defined]
        patcher = patch.dict(sys.modules, {"shap": fake_shap})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, model, rows=None, top_n=10, market="jp"):
        with patch("src.prediction.miss_shap.load_unified_model", return_value=model) as loader:
            result = compute_unified_miss_shap(
                market, "UnifiedStockXGBoost", _miss_rows() if rows is None else rows, top_n
            )
        return result, loader

    def test_shap_import_error_returns_empty(self):
        with (
            patch.dict(sys.modules, {"shap": None}),
            patch("src.prediction.miss_shap.load_unified_model") as loader,
        ):
            result = compute_unified_miss_shap("jp", "UnifiedStockXGBoost", _miss_rows(), 5)
        self.assertTrue(result.empty)
        loader.assert_not_called()

    def test_expected_features_unknown_returns_empty(self):
        result, _ = self._run(types.SimpleNamespace())
        self.assertTrue(result.empty)
        self.assertEqual(_WeightExplainer.calls, 0)

    def test_explainer_error_returns_empty_and_logs_error(self):
        _WeightExplainer.raise_error = True
        with patch.object(miss_shap, "logger") as logger:
            result, _ = self._run(_FakeModel(_EXPECTED))
        self.assertTrue(result.empty)
        logger.error.assert_called_once()
        self.assertTrue(logger.error.call_args.kwargs.get("exc_info"))

    def test_list_shap_values_uses_first(self):
        _WeightExplainer.as_list = True
        result, _ = self._run(_FakeModel(_EXPECTED))
        self.assertEqual(list(result["feature"]), ["rsi-14", "vol", "noise"])
        self.assertEqual(list(result["shap_mean"]), [3.0, 2.0, 1.0])

    def test_returns_original_names_ranked_without_market_encoded(self):
        result, _ = self._run(_FakeModel(_EXPECTED))
        self.assertEqual(list(result.columns), ["feature", "shap_mean", "shap_rank"])
        self.assertEqual(list(result["feature"]), ["rsi-14", "vol", "noise"])
        self.assertNotIn("market_encoded", list(result["feature"]))
        self.assertNotIn("rsi_14", list(result["feature"]))
        self.assertEqual(list(result["shap_rank"]), [1, 2, 3])

    def test_top_n_cuts_ranking(self):
        result, _ = self._run(_FakeModel(_EXPECTED), top_n=2)
        self.assertEqual(list(result["feature"]), ["rsi-14", "vol"])
        self.assertEqual(list(result["shap_rank"]), [1, 2])

    def test_no_model_feature_in_rows_returns_empty(self):
        rows = pd.DataFrame({"other": [1.0]})
        result, _ = self._run(_FakeModel(_EXPECTED), rows=rows)
        self.assertTrue(result.empty)
        self.assertEqual(_WeightExplainer.calls, 0)


class TestBuildMatrix(unittest.TestCase):
    def test_duplicate_normalized_names_keep_first(self):
        rows = pd.DataFrame([[1.0, 2.0]], columns=["a-b", "a_b"])
        X, names = _build_matrix("us", rows, ["a_b", "market_encoded"])
        assert X is not None
        self.assertEqual(names, {"a_b": "a-b"})
        self.assertEqual(list(X.columns), ["a_b", "market_encoded"])
        self.assertEqual(X["a_b"].tolist(), [1.0])

    def test_market_encoded_values(self):
        rows = pd.DataFrame({"rsi_14": [50.0, 55.0]})
        for market, code in (("us", 0.0), ("jp", 1.0), ("xx", -1.0)):
            with self.subTest(market=market):
                X, _ = _build_matrix(market, rows, ["rsi_14", "market_encoded"])
                assert X is not None
                self.assertEqual(X["market_encoded"].tolist(), [code, code])

    def test_reindexes_to_expected_and_coerces_numeric(self):
        rows = pd.DataFrame({"rsi_14": ["bad", "60"]})
        X, _ = _build_matrix("jp", rows, ["missing", "rsi_14", "market_encoded"])
        assert X is not None
        self.assertEqual(list(X.columns), ["missing", "rsi_14", "market_encoded"])
        self.assertTrue(X["missing"].isna().all())
        self.assertTrue(np.isnan(X["rsi_14"].iloc[0]))
        self.assertEqual(X["rsi_14"].iloc[1], 60.0)

    def test_only_market_encoded_present_returns_none(self):
        rows = pd.DataFrame({"other": [1.0]})
        with patch.object(miss_shap, "logger", MagicMock()) as logger:
            X, names = _build_matrix("jp", rows, ["rsi_14", "market_encoded"])
        self.assertIsNone(X)
        self.assertEqual(names, {"other": "other"})
        logger.warning.assert_called_once()


if __name__ == "__main__":
    unittest.main()
