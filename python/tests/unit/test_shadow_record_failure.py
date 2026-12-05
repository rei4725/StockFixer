"""ユニットテスト: 影の比べの記録（experiment_runs）だけが落ちても結果を返す（#2623）"""

from __future__ import annotations

import unittest
from contextlib import ExitStack
from unittest.mock import patch

import pandas as pd


def _df(model: str, hits: list, preds: list, actuals: list) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model_name": [model] * len(hits),
            "direction_match": hits,
            "predicted_ratio": preds,
            "actual_ratio": actuals,
        }
    )


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    # challenger のラベルを使わない比べにし、窓の絞りを通さない
    prod = _df("prod_v", [1, 0, 1, 0], [0.01, -0.01, 0.02, -0.02], [0.005, -0.003, 0.015, -0.01])
    chal = _df("chal_v", [1, 1, 1, 1], [0.02, 0.03, 0.01, 0.04], [0.02, 0.025, 0.01, 0.03])
    return prod, chal


def _evaluate(**patches):
    from src.prediction.shadow_evaluation import evaluate_shadow_models

    prod, chal = _frames()
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "src.prediction.shadow_evaluation.load_prediction_accuracy",
                side_effect=[prod, chal],
            )
        )
        dt = stack.enter_context(patch("src.prediction.shadow_evaluation.datetime"))
        for name, kwargs in patches.items():
            stack.enter_context(patch(f"src.prediction.shadow_evaluation.{name}", **kwargs))
        dt.now.return_value.strftime.return_value = "20261205_100000"
        return evaluate_shadow_models(production_version="prod_v", challenger_version="chal_v")


class TestRecordFailureKeepsResult(unittest.TestCase):
    def test_save_failure_returns_same_result_and_logs_error(self):
        expected = _evaluate(save_experiment_run={"return_value": None})

        with patch("src.prediction.shadow_evaluation.logger") as log:
            result = _evaluate(save_experiment_run={"side_effect": RuntimeError("db down")})

        self.assertEqual(result, expected)
        self.assertIn("challenger_wins", result)
        self.assertEqual(log.error.call_count, 2)
        messages = " ".join(str(c.args[0]) for c in log.error.call_args_list)
        self.assertIn("RuntimeError", messages)
        self.assertIn("production", messages)
        self.assertIn("challenger", messages)

    def test_first_record_failure_still_tries_second(self):
        roles: list = []

        def _record(**kwargs):
            roles.append(kwargs["role"])
            if kwargs["role"] == "production":
                raise RuntimeError("db down")

        result = _evaluate(_record_ab_result={"side_effect": _record})

        self.assertEqual(roles, ["production", "challenger"])
        self.assertIn("challenger_wins", result)


class TestLoadFailureStillRaises(unittest.TestCase):
    def test_raise_on_error_load_failure_propagates(self):
        from src.prediction.shadow_evaluation import evaluate_shadow_models

        with (
            patch(
                "src.prediction.shadow_evaluation.load_prediction_accuracy",
                side_effect=RuntimeError("read failed"),
            ),
            patch("src.prediction.shadow_evaluation._record_ab_result") as rec,
        ):
            with self.assertRaises(RuntimeError):
                evaluate_shadow_models(raise_on_error=True)
        rec.assert_not_called()


if __name__ == "__main__":
    unittest.main()
