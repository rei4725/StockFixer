"""8:50 の記録の締めと相関の値の写しを直に確かめるテスト（#3949）。

- finish_order_run: 印を立ててから1回だけ書き、entry_error だけを投げ直す
- note_corr_values: 評価しなかった朝を None で残し、銘柄の一覧は写しを持たせる

記録の鍵は増えうるので、stats 全体の一致では確かめない。
"""

import unittest
from unittest.mock import patch

from src.trading.execution.gate_record import (
    finish_order_run,
    note_corr_values,
    record_failed_run,
)
from src.trading.execution.stats import _new_stats
from src.trading.types import CorrelationGateResult

_SAVE = "src.trading.execution.gate_record.save_order_gate_record"


class TestFinishOrderRun(unittest.TestCase):
    def setUp(self):
        self.stats = _new_stats()
        self.written_at_save: list[bool] = []
        patcher = patch(_SAVE, side_effect=self._note_written)
        self.save = patcher.start()
        self.addCleanup(patcher.stop)

    def _note_written(self, stats, **_kwargs):
        self.written_at_save.append(stats["order_record_written"])

    def test_without_error_returns_same_stats_and_saves_once(self):
        self.assertFalse(self.stats["order_record_written"])

        result = finish_order_run(self.stats, market="jp", mode="paper")

        self.assertIs(result, self.stats)
        self.assertTrue(self.stats["order_record_written"])
        self.save.assert_called_once_with(
            self.stats, market="jp", mode="paper", entry_error=None, token_error=None
        )

    def test_entry_error_is_saved_once_then_raised(self):
        error = RuntimeError("新規の手順が落ちた")

        with self.assertRaises(RuntimeError) as cm:
            finish_order_run(self.stats, market="jp", mode="paper", entry_error=error)

        self.assertIs(cm.exception, error)
        self.save.assert_called_once_with(
            self.stats, market="jp", mode="paper", entry_error=error, token_error=None
        )
        # 印は書く前に立つ
        self.assertEqual(self.written_at_save, [True])

        # 投げ直した例外を外側が受けても、記録を書き直さない
        record_failed_run(self.stats, error, market="jp", mode="paper")
        self.save.assert_called_once()

    def test_token_error_is_saved_without_raising(self):
        error = RuntimeError("トークンを取れない")

        result = finish_order_run(self.stats, market="jp", mode="paper", token_error=error)

        self.assertIs(result, self.stats)
        self.assertTrue(self.stats["order_record_written"])
        self.save.assert_called_once_with(
            self.stats, market="jp", mode="paper", entry_error=None, token_error=error
        )


class TestNoteCorrValues(unittest.TestCase):
    def setUp(self):
        # 先に測った値が入った stats。測り直しの値で上書きされることも見る
        self.stats = _new_stats()
        self.stats["correlation_blocked"] = True
        self.stats["enc"] = 9.0
        self.stats["avg_correlation"] = 0.9
        self.stats["correlation_n_symbols"] = 9
        self.stats["correlation_symbols"] = ["9999"]

    def test_not_evaluated_morning_is_none(self):
        for is_allowed in (True, False):
            with self.subTest(is_allowed=is_allowed):
                self.setUp()
                note_corr_values(
                    self.stats,
                    CorrelationGateResult(
                        is_allowed=is_allowed,
                        enc=None,
                        enc_threshold=2.0,
                        avg_correlation=None,
                        n_symbols=None,
                        symbols=None,
                    ),
                )

                self.assertIsNone(self.stats["correlation_blocked"])
                self.assertIsNone(self.stats["enc"])
                self.assertIsNone(self.stats["avg_correlation"])
                self.assertIsNone(self.stats["correlation_n_symbols"])
                self.assertIsNone(self.stats["correlation_symbols"])

    def test_evaluated_morning_is_opposite_of_allowed(self):
        for is_allowed, blocked in ((True, False), (False, True)):
            with self.subTest(is_allowed=is_allowed):
                self.setUp()
                symbols = ["7203", "6758"]
                note_corr_values(
                    self.stats,
                    CorrelationGateResult(
                        is_allowed=is_allowed,
                        enc=1.5,
                        enc_threshold=2.0,
                        avg_correlation=0.4,
                        n_symbols=2,
                        symbols=symbols,
                    ),
                )

                self.assertIs(self.stats["correlation_blocked"], blocked)
                self.assertEqual(self.stats["enc"], 1.5)
                self.assertEqual(self.stats["avg_correlation"], 0.4)
                self.assertEqual(self.stats["correlation_n_symbols"], 2)
                self.assertEqual(self.stats["correlation_symbols"], ["7203", "6758"])
                self.assertIsNot(self.stats["correlation_symbols"], symbols)

    def test_zero_symbols_is_evaluated(self):
        """0銘柄は評価した朝である。None の朝と混ぜない。"""
        note_corr_values(
            self.stats,
            CorrelationGateResult(
                is_allowed=True,
                enc=0.0,
                enc_threshold=2.0,
                avg_correlation=0.0,
                n_symbols=0,
                symbols=[],
            ),
        )

        self.assertIs(self.stats["correlation_blocked"], False)
        self.assertEqual(self.stats["correlation_n_symbols"], 0)
        self.assertEqual(self.stats["correlation_symbols"], [])


if __name__ == "__main__":
    unittest.main()
