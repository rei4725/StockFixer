"""ユニットテスト: 昇格ゲートの物差しを市場と取引日で束ねる（#2235）。

1回の予想は jp と us を同じ predicted_at で書く。predicted_at ごとに束ねると、市場の間の水準の
差を銘柄の間のばらつきと並べの腕に数える。影の比べ（evaluate_shadow_models）と同じ鍵にそろえる。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

_PREDICTED_AT = ("20261119_060000", "20261120_060000")


def _rows(model_name: str, jp_pred: list, us_pred: list, jp_actual: list, us_actual: list):
    """2回の予想で、jp と us を同じ predicted_at に持つ行。"""
    records = []
    for predicted_at in _PREDICTED_AT:
        for market, preds, actuals in (("jp", jp_pred, jp_actual), ("us", us_pred, us_actual)):
            for i, (pred, actual) in enumerate(zip(preds, actuals)):
                records.append(
                    {
                        "model_name": model_name,
                        "market": market,
                        "symbol": f"{market.upper()}{i}",
                        "predicted_at": predicted_at,
                        "horizon": 1,
                        "predicted_ratio": pred,
                        "actual_ratio": actual,
                        "direction_match": int((pred >= 0) == (actual >= 0)),
                    }
                )
    return pd.DataFrame(records)


def _wf_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model_name": ["shadow", "current"],
            "total_return": [0.06, 0.04],
            "max_drawdown": [-0.08, -0.12],
            "sharpe_ratio": [0.7, 0.6],
        }
    )


def _evaluate(frames: dict):
    from src.prediction.promotion_gate import evaluate_promotion

    def _load(horizon, limit, model_name, days):
        return frames.get(model_name, pd.DataFrame())

    with (
        patch(
            "src.prediction.promotion_gate._load_latest_wf_summary",
            return_value=(_wf_df(), "wf_summary_20261122.csv"),
        ),
        patch("src.prediction.promotion_gate.load_prediction_accuracy", side_effect=_load),
        patch("src.prediction.promotion_gate._collect_run_ids", return_value=[]),
    ):
        return evaluate_promotion("shadow", "current")


# 市場ごとには定数で、市場の間だけ水準が違う challenger
_CONSTANT_PER_MARKET = _rows(
    "shadow",
    jp_pred=[0.01, 0.01, 0.01],
    us_pred=[0.03, 0.03, 0.03],
    jp_actual=[0.02, -0.01, 0.005],
    us_actual=[0.01, 0.04, -0.02],
)
# 市場の中の並べは逆、市場の間の水準の差は実際の水準の差と同じ向き
_SHADOW_RANKED = _rows(
    "shadow",
    jp_pred=[0.01, 0.02, 0.03],
    us_pred=[0.05, 0.06, 0.07],
    jp_actual=[0.03, 0.02, 0.01],
    us_actual=[0.07, 0.06, 0.05],
)
_CURRENT_RANKED = _rows(
    "current",
    jp_pred=[0.03, 0.01, 0.02],
    us_pred=[-0.01, 0.0, 0.02],
    jp_actual=[0.03, 0.02, 0.01],
    us_actual=[0.07, 0.06, 0.05],
)


class TestPredictionSpreadMarketDay(unittest.TestCase):
    def test_constant_per_market_fails_spread(self):
        """市場の間の水準の差だけでは、基準6のばらつきに数えない。"""
        result = _evaluate({"shadow": _CONSTANT_PER_MARKET, "current": _CURRENT_RANKED})
        crit = result.criteria["prediction_spread"]
        self.assertIs(crit["passed"], False)
        self.assertAlmostEqual(crit["shadow"], 0.0)
        self.assertIn("prediction_spread", result.reason)
        self.assertFalse(result.eligible)


class TestDailyRankCorrMatchesShadowEvaluation(unittest.TestCase):
    def test_hit_rate_criteria_rank_corr_equals_shadow_evaluation(self):
        from src.prediction.baseline_metrics import baseline_metrics
        from src.prediction.shadow_evaluation import evaluate_shadow_models

        frames = {"shadow": _SHADOW_RANKED, "current": _CURRENT_RANKED}

        def _load(**kwargs):
            return frames.get(kwargs["model_name"], pd.DataFrame())

        with (
            patch("src.prediction.shadow_evaluation.load_prediction_accuracy", side_effect=_load),
            patch("src.prediction.shadow_evaluation._record_ab_result"),
        ):
            shadow_eval = evaluate_shadow_models(
                production_version="current", challenger_version="shadow"
            )
        result = _evaluate(frames)
        crit = result.criteria["hit_rate"]

        self.assertIsNotNone(shadow_eval["challenger_daily_rank_corr"])
        self.assertAlmostEqual(
            crit["shadow_daily_rank_corr"], shadow_eval["challenger_daily_rank_corr"]
        )
        self.assertAlmostEqual(
            crit["current_daily_rank_corr"], shadow_eval["production_daily_rank_corr"]
        )
        # predicted_at ごとの束ね方とは値が違う行であること
        pooled = baseline_metrics(_SHADOW_RANKED)["daily_rank_corr"]
        self.assertNotAlmostEqual(crit["shadow_daily_rank_corr"], pooled)


class TestSavePromotionResultBasis(unittest.TestCase):
    def test_json_has_daily_rank_corr_basis(self):
        from src.prediction.promotion_gate import save_promotion_result

        result = _evaluate({"shadow": _SHADOW_RANKED, "current": _CURRENT_RANKED})
        self.assertEqual(result.daily_rank_corr_basis, "market_day")
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.prediction.promotion_gate.get_results_dir", return_value=tmp):
                path = save_promotion_result(result)
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.assertEqual(payload["daily_rank_corr_basis"], "market_day")


if __name__ == "__main__":
    unittest.main()
