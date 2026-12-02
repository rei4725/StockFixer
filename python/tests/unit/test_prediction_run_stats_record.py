"""
予想の回ごとのクリップと0埋めの数を results/prediction_run_stats に残すことのテスト（#2422）
"""

import json
import os
import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

_STATS = "src.prediction.prediction_run_stats"
_RECORD = "src.prediction.prediction_run_stats_record"
_NOW = datetime(2026, 11, 25, 16, 30, tzinfo=ZoneInfo("Asia/Tokyo"))


def _record_path(label: str) -> str:
    from src.utils.data_path_utils import get_results_dir

    return os.path.join(get_results_dir(), "prediction_run_stats", f"2026-11-25_{label}.json")


def _read(label: str) -> dict:
    with open(_record_path(label), encoding="utf-8") as f:
        return json.load(f)


class TestRunStatsRecord(unittest.TestCase):
    def _run(self, label: str = "unified") -> None:
        from src.prediction.prediction_run_stats import (
            collect_prediction_run_stats,
            record_clip,
            record_zero_fill,
        )

        with patch(f"{_STATS}.logger"), patch(f"{_RECORD}.now_jst", return_value=_NOW):
            with collect_prediction_run_stats(label):
                record_clip("us", 1, 0.10, 0.03)
                record_clip("us", 1, -0.10, 0.03)
                record_clip("us", 1, 0.01, None)
                record_clip("jp", 5, 0.01, 0.03)
                record_zero_fill("us", 1, ["feat_b", "feat_a"])
                record_zero_fill("us", 1, ["feat_b"])
                record_zero_fill("us", 1, [])
                record_zero_fill("jp", 5, [])

    def test_writes_counts_per_market_horizon(self):
        """回の終わりに、市場・ホライズンごとの数と0埋めの名前ごとの数を書く"""
        self._run()
        data = _read("unified")

        self.assertEqual(data["date"], "2026-11-25")
        self.assertEqual(data["label"], "unified")
        self.assertIn("recorded_at", data)
        by_key = {(g["market"], g["horizon"]): g for g in data["groups"]}
        self.assertEqual(set(by_key), {("us", 1), ("jp", 5)})
        us = by_key[("us", 1)]
        self.assertEqual(
            (
                us["total"],
                us["clipped_upper"],
                us["clipped_lower"],
                us["no_atr"],
                us["fill_total"],
                us["filled_symbols"],
            ),
            (3, 1, 1, 1, 3, 2),
        )
        self.assertEqual(us["filled_features"], {"feat_a": 1, "feat_b": 2})
        jp = by_key[("jp", 5)]
        self.assertEqual((jp["total"], jp["filled_symbols"], jp["filled_features"]), (1, 0, {}))

    def test_same_day_rerun_overwrites(self):
        """同じ日・同じ回のやり直しは上書きする"""
        from src.prediction.prediction_run_stats import collect_prediction_run_stats, record_clip

        self._run()
        with patch(f"{_STATS}.logger"), patch(f"{_RECORD}.now_jst", return_value=_NOW):
            with collect_prediction_run_stats("unified"):
                record_clip("us", 1, 0.0, 0.03)

        data = _read("unified")
        self.assertEqual(len(data["groups"]), 1)
        self.assertEqual(data["groups"][0]["total"], 1)

    def test_label_in_file_name(self):
        """回の名前ごとに別のファイルにする"""
        self._run("challenger")
        self.assertTrue(os.path.exists(_record_path("challenger")))
        self.assertFalse(os.path.exists(_record_path("unified")))


class TestRunStatsRecordFailure(unittest.TestCase):
    def test_write_error_does_not_change_result(self):
        """書けなくても、囲んだ回の値は変わらず、logger.error に残すだけ"""
        from src.prediction.prediction_run_stats import collect_prediction_run_stats, record_clip

        with (
            patch(f"{_STATS}.logger"),
            patch(f"{_RECORD}.write_json_atomic", side_effect=OSError("disk full")),
            patch(f"{_RECORD}.logger") as mock_logger,
        ):
            with collect_prediction_run_stats("unified"):
                record_clip("us", 1, 0.10, 0.03)
                result = [1, 2, 3]

        self.assertEqual(result, [1, 2, 3])
        mock_logger.error.assert_called_once()

    def test_write_error_keeps_body_exception(self):
        """書けなくても、囲んだ回の例外はそのまま外に出る"""
        from src.prediction.prediction_run_stats import collect_prediction_run_stats

        with (
            patch(f"{_STATS}.logger"),
            patch(f"{_RECORD}.write_json_atomic", side_effect=OSError("disk full")),
            patch(f"{_RECORD}.logger"),
        ):
            with self.assertRaises(ValueError) as ctx:
                with collect_prediction_run_stats("unified"):
                    raise ValueError("boom")

        self.assertEqual(str(ctx.exception), "boom")

    def test_log_lines_unchanged_with_record(self):
        """記録を足しても、ログの行は2本のまま"""
        from src.prediction.prediction_run_stats import collect_prediction_run_stats, record_clip

        with patch(f"{_STATS}.logger") as mock_logger:
            with collect_prediction_run_stats("unified"):
                record_clip("us", 1, 0.10, 0.03)

        lines = [c.args[0] % c.args[1:] for c in mock_logger.info.call_args_list]
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("予想のATRクリップ: run=unified market=us horizon=1"))


if __name__ == "__main__":
    unittest.main()
