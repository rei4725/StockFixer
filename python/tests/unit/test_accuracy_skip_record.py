"""採点で飛ばした理由ごとの件数を results/accuracy_skips に残す記録のテスト（#2648）。"""

import json
import os
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

_SKIPPED = {
    "必須の値なし": 1,
    "外した回": 2,
    "predicted_at形式不正": 3,
    "予想値段なし": 4,
    "足なし": 5,
    "まだデータなし": 6,
    "分割の比が合わない": 7,
    "記録待ちの分割の段差": 8,
    "足の読み込み失敗": 9,
}

# 2026-12-05 01:00 UTC = 2026-12-05 10:00 JST
_NOW = datetime(2026, 12, 5, 1, 0, tzinfo=timezone.utc)


class TestWriteAccuracySkipRecord(unittest.TestCase):
    def test_writes_counts_as_is(self):
        """9つの理由の件数と各件数がそのまま JSON に出る"""
        from src.prediction.accuracy_skip_record import write_accuracy_skip_record

        with TemporaryDirectory() as tmp:
            path = write_accuracy_skip_record(
                model_name="production",
                horizon=1,
                loaded=100,
                scored=55,
                saved=54,
                skipped=_SKIPPED,
                out_dir=tmp,
                now=_NOW,
            )
            self.assertEqual(path, os.path.join(tmp, "2026-12-05_production.json"))
            data = json.loads(Path(path).read_text(encoding="utf-8"))

        self.assertEqual(data["date"], "2026-12-05")
        self.assertEqual(data["model_name"], "production")
        self.assertEqual(data["horizon"], 1)
        self.assertEqual(data["loaded"], 100)
        self.assertEqual(data["scored"], 55)
        self.assertEqual(data["saved"], 54)
        self.assertEqual(data["skipped"], _SKIPPED)
        self.assertIn("recorded_at", data)

    def test_same_day_same_model_overwrites(self):
        """同じ日・同じ model_name の2回目は上書きになり、別の model_name は別のファイル"""
        from src.prediction.accuracy_skip_record import write_accuracy_skip_record

        with TemporaryDirectory() as tmp:
            first = write_accuracy_skip_record("production", 1, 10, 5, 5, _SKIPPED, tmp, _NOW)
            second = write_accuracy_skip_record("production", 1, 20, 7, 6, _SKIPPED, tmp, _NOW)
            other = write_accuracy_skip_record("challenger", 1, 30, 9, 9, _SKIPPED, tmp, _NOW)
            self.assertEqual(first, second)
            self.assertNotEqual(first, other)
            data = json.loads(Path(second).read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(os.listdir(tmp)),
                sorted(["2026-12-05_production.json", "2026-12-05_challenger.json"]),
            )

        self.assertEqual((data["loaded"], data["scored"], data["saved"]), (20, 7, 6))

    def test_write_failure_returns_none(self):
        """書き込みに失敗しても例外を出さず None を返す"""
        from src.prediction import accuracy_skip_record

        with (
            TemporaryDirectory() as tmp,
            patch.object(
                accuracy_skip_record, "write_json_atomic", side_effect=OSError("disk full")
            ),
        ):
            result = accuracy_skip_record.write_accuracy_skip_record(
                "production", 1, 1, 1, 1, _SKIPPED, tmp, _NOW
            )
        self.assertIsNone(result)

    def test_default_dir_is_not_accuracy_dir(self):
        """既定の置き場は results/accuracy_skips で、results/accuracy の直下ではない"""
        from src.prediction.accuracy_skip_record import get_accuracy_skip_record_dir
        from src.utils.data_path_utils import get_results_dir

        self.assertEqual(
            get_accuracy_skip_record_dir(), os.path.join(get_results_dir(), "accuracy_skips")
        )


_PRED = pd.DataFrame(
    {
        "market": ["jp", "jp", "jp"],
        "symbol": ["7203", "6758", "9984"],
        "predicted_at": ["20260416_120000", "20260416_120000", "bad"],
        "avg_pred_price": [1050.0, 2100.0, 3000.0],
        "current_price": [1000.0, 2000.0, 3000.0],
    }
)


def _bars(close: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"Close": [close, close * 1.04]},
        index=pd.to_datetime(["2026-04-16", "2026-04-17"]),
    )


def _ohlcv(market, symbol, *args, **kwargs):
    return None if symbol == "6758" else _bars(1000.0)


@patch("src.prediction.db.load_drift_summary")
@patch("src.prediction.db.save_prediction_accuracy")
@patch("src.utils.db.load_raw_ohlcv")
@patch("src.prediction.db.load_prediction_results")
class TestRunAccuracyCheckWritesSkipRecord(unittest.TestCase):
    def _setup(self, mock_load, mock_ohlcv, mock_save, mock_drift):
        mock_load.return_value = _PRED
        mock_ohlcv.side_effect = _ohlcv
        mock_save.return_value = 1
        mock_drift.return_value = pd.DataFrame({"x": [1]})

    def test_record_written_and_result_unchanged(
        self, mock_load, mock_ohlcv, mock_save, mock_drift
    ):
        """記録のファイルが書かれ、返す表と保存に渡る行は今までどおり"""
        from src.prediction.accuracy_skip_record import get_accuracy_skip_record_dir
        from src.prediction.prediction_pipeline import run_accuracy_check

        self._setup(mock_load, mock_ohlcv, mock_save, mock_drift)
        result = run_accuracy_check(horizon=1, model_name="challenger")

        pd.testing.assert_frame_equal(result, pd.DataFrame({"x": [1]}))
        rows = mock_save.call_args[0][0]
        self.assertEqual([r["symbol"] for r in rows], ["7203"])
        self.assertEqual(rows[0]["actual_price"], 1040.0)

        files = os.listdir(get_accuracy_skip_record_dir())
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].endswith("_challenger.json"))
        data = json.loads(
            Path(get_accuracy_skip_record_dir(), files[0]).read_text(encoding="utf-8")
        )
        self.assertEqual((data["loaded"], data["scored"], data["saved"]), (3, 1, 1))
        self.assertEqual(data["skipped"]["足なし"], 1)
        self.assertEqual(data["skipped"]["predicted_at形式不正"], 1)
        self.assertEqual(sum(data["skipped"].values()), 2)

    def test_record_failure_does_not_change_result(
        self, mock_load, mock_ohlcv, mock_save, mock_drift
    ):
        """記録の書き込みが例外を投げても、戻り値と保存の行は変わらない"""
        from src.prediction import accuracy_skip_record
        from src.prediction.prediction_pipeline import run_accuracy_check

        self._setup(mock_load, mock_ohlcv, mock_save, mock_drift)
        with patch.object(
            accuracy_skip_record, "write_json_atomic", side_effect=OSError("disk full")
        ):
            result = run_accuracy_check(horizon=1, model_name="challenger")

        pd.testing.assert_frame_equal(result, pd.DataFrame({"x": [1]}))
        rows = mock_save.call_args[0][0]
        self.assertEqual([r["symbol"] for r in rows], ["7203"])

    def test_record_failure_keeps_read_failure_exception(
        self, mock_load, mock_ohlcv, mock_save, mock_drift
    ):
        """記録が書けなくても、足の読み込み失敗の例外は今までどおり出る"""
        from src.prediction import accuracy_skip_record
        from src.prediction.prediction_pipeline import run_accuracy_check

        def ohlcv(market, symbol, *args, raise_on_error=False, **kwargs):
            if symbol == "6758":
                raise RuntimeError("DB error")
            return _bars(1000.0)

        self._setup(mock_load, mock_ohlcv, mock_save, mock_drift)
        mock_ohlcv.side_effect = ohlcv
        with (
            patch.object(
                accuracy_skip_record, "write_json_atomic", side_effect=OSError("disk full")
            ),
            self.assertRaises(RuntimeError) as ctx,
        ):
            run_accuracy_check(horizon=1, model_name="challenger")

        self.assertIn("jp/6758", str(ctx.exception))
        mock_save.assert_called_once()


if __name__ == "__main__":
    unittest.main()
