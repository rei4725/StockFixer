"""日次の採点で足を読めない銘柄を足なしと分け、保存の後に例外にするテスト（#2392）。"""

import unittest
from unittest.mock import patch

import pandas as pd

_PRED = pd.DataFrame(
    {
        "market": ["jp", "jp"],
        "symbol": ["7203", "6758"],
        "predicted_at": ["20260416_120000", "20260416_120000"],
        "avg_pred_price": [1050.0, 2100.0],
        "current_price": [1000.0, 2000.0],
    }
)


def _bars(close: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"Close": [close, close * 1.04]},
        index=pd.to_datetime(["2026-04-16", "2026-04-17"]),
    )


class TestAccuracyOhlcvReadFailure(unittest.TestCase):
    @patch("src.prediction.db.load_drift_summary")
    @patch("src.prediction.db.save_prediction_accuracy")
    @patch("src.utils.db.load_raw_ohlcv")
    @patch("src.prediction.db.load_prediction_results")
    def test_read_error_saves_other_rows_then_raises(
        self, mock_load, mock_ohlcv, mock_save, mock_drift
    ):
        """1銘柄の足が読めないとき、他の銘柄の行を保存してから例外になる"""
        from src.prediction.prediction_pipeline import run_accuracy_check

        def ohlcv(market, symbol, *args, raise_on_error=False, **kwargs):
            if symbol == "6758":
                if raise_on_error:
                    raise RuntimeError("DB error")
                return None
            return _bars(1000.0)

        mock_load.return_value = _PRED
        mock_ohlcv.side_effect = ohlcv
        mock_save.return_value = 1
        mock_drift.return_value = pd.DataFrame()

        with self.assertRaises(RuntimeError) as ctx:
            run_accuracy_check(horizon=1)

        mock_save.assert_called_once()
        rows = mock_save.call_args[0][0]
        self.assertEqual([r["symbol"] for r in rows], ["7203"])
        self.assertIn("jp/6758", str(ctx.exception))

    @patch("src.prediction.db.load_drift_summary")
    @patch("src.prediction.db.save_prediction_accuracy")
    @patch("src.utils.db.load_raw_ohlcv")
    @patch("src.prediction.db.load_prediction_results")
    def test_missing_bars_still_skipped_without_error(
        self, mock_load, mock_ohlcv, mock_save, mock_drift
    ):
        """足が本当に無い銘柄は今までどおり足なしで飛ばし、例外にしない"""
        from src.prediction.prediction_pipeline import run_accuracy_check

        def ohlcv(market, symbol, *args, **kwargs):
            return None if symbol == "6758" else _bars(1000.0)

        mock_load.return_value = _PRED
        mock_ohlcv.side_effect = ohlcv
        mock_save.return_value = 1
        mock_drift.return_value = pd.DataFrame({"x": [1]})

        result = run_accuracy_check(horizon=1)

        self.assertFalse(result.empty)
        rows = mock_save.call_args[0][0]
        self.assertEqual([r["symbol"] for r in rows], ["7203"])

    @patch("src.prediction.db.load_drift_summary")
    @patch("src.prediction.db.save_prediction_accuracy")
    @patch("src.utils.db.load_raw_ohlcv")
    @patch("src.prediction.db.load_prediction_results")
    def test_drift_summary_read_error_raises(self, mock_load, mock_ohlcv, mock_save, mock_drift):
        """集計の読み込みが例外のとき、空の表を返さず例外を出す"""
        from src.prediction.prediction_pipeline import run_accuracy_check

        def drift(*args, raise_on_error=False, **kwargs):
            if raise_on_error:
                raise RuntimeError("drift read error")
            return pd.DataFrame()

        mock_load.return_value = _PRED.iloc[:1]
        mock_ohlcv.return_value = _bars(1000.0)
        mock_save.return_value = 1
        mock_drift.side_effect = drift

        with self.assertRaises(RuntimeError):
            run_accuracy_check(horizon=1)
        mock_save.assert_called_once()


class TestLoadRawOhlcvRaiseOnError(unittest.TestCase):
    def _run(self, **kwargs):
        from src.utils.db import market_data

        class _Con:
            def __enter__(self):
                return object()

            def __exit__(self, *a):
                return False

        with (
            patch.object(market_data, "_db_connection", return_value=_Con()),
            patch.object(market_data.pd, "read_sql", side_effect=RuntimeError("DB error")),
        ):
            return market_data.load_raw_ohlcv("jp", "7203", **kwargs)

    def test_default_returns_none_on_error(self):
        """既定（raise_on_error=False）は今までどおり None を返す"""
        self.assertIsNone(self._run())

    def test_raise_on_error_raises(self):
        """raise_on_error=True は読み込みの例外を投げ直す"""
        with self.assertRaises(RuntimeError):
            self._run(raise_on_error=True)


if __name__ == "__main__":
    unittest.main()
