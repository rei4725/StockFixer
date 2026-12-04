"""B-3 の定数の予想を、標準偏差 == 0 でなく定数の線で見るテスト（#2531）。

全銘柄に同じ r を出すモデルでも、ensemble_diff_ratio の価格の往復の丸めで
diff_ratio は銘柄ごとに 1e-17〜1e-16 の桁で揺れ、pstdev は 0 にならない。
"""

import unittest
from typing import List, Optional

import pandas as pd

from src.prediction.constant_prediction import CONSTANT_PREDICTION_STD
from src.prediction.output_invariants import (
    PredictionRunStats,
    build_run_stats_from_results,
    evaluate_output_invariants,
)
from src.prediction.types import PredictionResult
from src.prediction.unified_ensemble import ensemble_diff_ratio

REQUESTED = ["UnifiedStockXGBoost", "UnifiedStockLightGBM"]


class _ConstantModel:
    """どの行にも同じ変化率 r を返すモデル。"""

    feature_names_in_ = ["f1"]

    def __init__(self, r: float) -> None:
        self._r = r

    def predict(self, X: pd.DataFrame) -> List[float]:
        return [self._r] * len(X)


def _equal_weights(market: str, symbol: str, names: List[str]) -> List[float]:
    return [1.0 / len(names)] * len(names)


def _constant_rows(count: int, r: float = 0.01) -> List[PredictionResult]:
    """定数のモデル2つを ensemble_diff_ratio の価格の往復に通した予想の列。現値は銘柄ごとに違う。"""
    models = [(name, _ConstantModel(r)) for name in REQUESTED]
    rows = []
    for i in range(count):
        price = 1234.567 + i * 37.31
        outcome = ensemble_diff_ratio(
            pd.DataFrame({"f1": [0.0]}),
            price,
            "jp",
            str(7000 + i),
            5,
            models,
            weights_fn=_equal_weights,
        )
        assert outcome is not None
        rows.append(
            PredictionResult(
                market="jp",
                symbol=str(7000 + i),
                current_price=price,
                avg_pred_price=price * (1 + outcome.diff_ratio),
                diff_ratio=outcome.diff_ratio,
                model_count=outcome.model_count,
            )
        )
    return rows


def _spread_rows(count: int, step: float) -> List[PredictionResult]:
    rows = []
    for i in range(count):
        price = 1000.0 + i
        diff_ratio = step * (i - count / 2)
        rows.append(
            PredictionResult(
                market="jp",
                symbol=str(7000 + i),
                current_price=price,
                avg_pred_price=price * (1 + diff_ratio),
                diff_ratio=diff_ratio,
                model_count=2,
            )
        )
    return rows


def _evaluate(rows, previous: Optional[PredictionRunStats] = None):
    return evaluate_output_invariants(
        requested_model_names=REQUESTED,
        loaded_model_names=list(REQUESTED),
        output_rows=rows,
        previous_stats=previous,
    )


class TestConstantPredictionLine(unittest.TestCase):
    def test_round_trip_constant_model_fires_b3_absolute(self):
        rows = _constant_rows(50)
        stats = build_run_stats_from_results(rows)
        assert stats is not None
        # 往復の丸めで 0 にならないことが、この直しの前提
        self.assertGreater(stats.diff_ratio_stdev, 0.0)
        self.assertLess(stats.diff_ratio_stdev, CONSTANT_PREDICTION_STD)

        report = _evaluate(rows)

        b3 = [v for v in report.violations if v.violation_id == "B-3"]
        self.assertEqual(len(b3), 1)
        self.assertEqual(b3[0].threshold, CONSTANT_PREDICTION_STD)
        self.assertNotIn("標準偏差 0", b3[0].description)
        self.assertNotIn("分散ゼロ", b3[0].description)

    def test_second_day_constant_fires_b3(self):
        rows = _constant_rows(50)
        today = build_run_stats_from_results(rows)
        assert today is not None
        previous = PredictionRunStats(
            symbol_count=50, median_model_count=2.0, diff_ratio_stdev=today.diff_ratio_stdev
        )

        report = _evaluate(rows, previous)

        self.assertEqual(report.violation_ids.count("B-3"), 1)

    def test_previous_constant_does_not_compare_ratio(self):
        """前の回が定数の線より小さいなら、今の回が健全でも比を取って急拡大と鳴らさない。"""
        previous = PredictionRunStats(
            symbol_count=705, median_model_count=2.0, diff_ratio_stdev=6e-17
        )

        report = _evaluate(_spread_rows(705, step=0.00005), previous)

        self.assertNotIn("B-3", report.violation_ids)

    def test_production_scale_stdev_does_not_fire_b3(self):
        for step in (0.00001, 0.0001):
            rows = _spread_rows(705, step=step)
            stats = build_run_stats_from_results(rows)
            assert stats is not None
            self.assertGreaterEqual(stats.diff_ratio_stdev, 0.002)
            self.assertLessEqual(stats.diff_ratio_stdev, 0.03)
            with self.subTest(stdev=stats.diff_ratio_stdev):
                self.assertNotIn("B-3", _evaluate(rows).violation_ids)

    def test_single_symbol_does_not_fire_b3(self):
        self.assertNotIn("B-3", _evaluate(_constant_rows(1)).violation_ids)


if __name__ == "__main__":
    unittest.main()
