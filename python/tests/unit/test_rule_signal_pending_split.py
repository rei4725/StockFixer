"""ユニットテスト: ルールの日次シグナルの、記録待ちの分割の段差の確かめ（#3330）"""

from __future__ import annotations

import unittest
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.domain.split_steps import SPLIT_RECORD_NEAR_WEEKDAYS

_SIGNAL_DATE = date(2024, 3, 22)


class _Port:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def get_ohlcv_with_indicators(self, ticker, lookback_days):
        return self._df


def _make_ohlcv(n: int = 60) -> pd.DataFrame:
    idx = pd.bdate_range(end="2024-03-22", periods=n)
    close = np.linspace(1000, 1100, n)
    return pd.DataFrame(
        {
            "Open": close - 5,
            "High": close + 10,
            "Low": close - 10,
            "Close": close,
            "Volume": np.full(n, 500_000, dtype=float),
        },
        index=idx,
    )


def _with_step(ratio: float, bars_from_end: int) -> pd.DataFrame:
    """最後から bars_from_end 本目の足から先の値段を ratio 倍にした足を返す。"""
    df = _make_ohlcv()
    for col in ["Open", "High", "Low", "Close"]:
        pos = df.columns.get_loc(col)
        df.iloc[-bars_from_end:, pos] = df.iloc[-bars_from_end:, pos] * ratio
    return df


def _generate(df: pd.DataFrame):
    from src.rule_engine.pipeline import generate_rule_signals

    effective_df = pd.DataFrame(
        [{"symbol": "7203", "best_rule": "rsi_contrarian", "win_rate": 0.6, "net_profit": 1}]
    )
    with (
        patch("src.rule_engine.pipeline.load_effective_rules", return_value=effective_df),
        patch("src.rule_engine.pipeline.upsert_rule_signal") as mock_upsert,
    ):
        batch = generate_rule_signals("jp", signal_date=_SIGNAL_DATE, market_data_port=_Port(df))
    return batch, mock_upsert


class TestRuleSignalPendingSplit(unittest.TestCase):
    def test_pending_split_step_is_unavailable_and_not_saved(self):
        """最後の足の数日内に比 0.5 の段差があれば、出せない銘柄にして保存しない（#3330）。"""
        df = _with_step(0.5, 2)
        with self.assertLogs("src.rule_engine.pipeline", level="WARNING") as logs:
            batch, mock_upsert = _generate(df)
        self.assertEqual(batch.signals, [])
        self.assertEqual(len(batch.unavailable), 1)
        self.assertEqual(batch.unavailable[0].symbol, "7203")
        self.assertEqual(batch.unavailable[0].reason, "記録待ちの分割")
        mock_upsert.assert_not_called()
        joined = "\n".join(logs.output)
        self.assertIn("jp/7203", joined)
        self.assertIn("2024-03-21", joined)

    def test_get_today_signal_appends_reason(self):
        from src.rule_engine.pipeline import _get_today_signal

        reasons: list[str] = []
        result = _get_today_signal(
            "jp", "7203", "rsi_contrarian", _Port(_with_step(0.5, 1)), _SIGNAL_DATE, reasons
        )
        self.assertIsNone(result)
        self.assertEqual(reasons, ["記録待ちの分割"])

    def test_signals_still_come_out_without_pending_split(self):
        """段差の無い足・分割の比でない段差・古い段差では、今までどおりシグナルを出す。"""
        old = SPLIT_RECORD_NEAR_WEEKDAYS + 5
        cases = {
            "段差なし": _make_ohlcv(),
            "分割の比でない段差": _with_step(0.4, 2),
            "古い段差": _with_step(0.5, old),
        }
        for name, df in cases.items():
            with self.subTest(case=name):
                batch, mock_upsert = _generate(df)
                self.assertEqual([s["symbol"] for s in batch.signals], ["7203"])
                self.assertEqual(batch.unavailable, [])
                mock_upsert.assert_called_once()
                self.assertEqual(batch.signals[0]["price"], float(df["Close"].iloc[-1]))


if __name__ == "__main__":
    unittest.main()
