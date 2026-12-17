"""_cap_per_run と _count_dropped の枝を直に呼んで確かめる（#3476）。

門で新規を止めた回（allowed が偽）の落としを max_orders_per_run に数えないこと、
上限の内なら鍵を足さないこと、上限を超えた分だけを先頭からの順で落として数えることを留める。
"""

import unittest
from unittest.mock import patch

import pandas as pd

from src.trading.execution.selection import _cap_per_run, _count_dropped
from src.trading.execution.stats import _new_stats

_CAP_PATH = "src.trading.execution.selection.MAX_ORDERS_PER_RUN"


def _candidates(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": [f"S{i}" for i in range(n)],
            "change_rate": [float(n - i) for i in range(n)],
        }
    )


class TestCountDropped(unittest.TestCase):
    def test_zero_or_negative_does_nothing(self) -> None:
        for n in (0, -1):
            with self.subTest(n=n):
                stats = _new_stats()
                _count_dropped(stats, n, "sector_cap", "業種の上限")
                self.assertEqual(stats["skipped"], 0)
                self.assertEqual(stats["skip_reasons"], {})

    def test_positive_counts_each_drop(self) -> None:
        stats = _new_stats()
        _count_dropped(stats, 3, "sector_cap", "業種の上限")
        self.assertEqual(stats["skipped"], 3)
        self.assertEqual(stats["skip_reasons"], {"sector_cap": 3})
        self.assertEqual(stats["skipped_min_change"], 0)


class TestCapPerRun(unittest.TestCase):
    def test_not_allowed_returns_empty_without_counting(self) -> None:
        stats = _new_stats()
        candidates = _candidates(5)
        with patch(_CAP_PATH, 2):
            result = _cap_per_run(candidates, stats, allowed=False)
        self.assertEqual(len(result), 0)
        self.assertEqual(list(result.columns), list(candidates.columns))
        self.assertEqual(stats["skipped"], 0)
        self.assertEqual(stats["skip_reasons"], {})

    def test_within_cap_returns_all_without_key(self) -> None:
        for n in (0, 1, 2):
            with self.subTest(n=n):
                stats = _new_stats()
                candidates = _candidates(n)
                with patch(_CAP_PATH, 2):
                    result = _cap_per_run(candidates, stats)
                self.assertEqual(result["symbol"].tolist(), candidates["symbol"].tolist())
                self.assertEqual(stats["skipped"], 0)
                self.assertNotIn("max_orders_per_run", stats["skip_reasons"])

    def test_over_cap_keeps_head_in_order_and_counts_rest(self) -> None:
        stats = _new_stats()
        candidates = _candidates(5)
        with patch(_CAP_PATH, 2):
            result = _cap_per_run(candidates, stats)
        self.assertEqual(result["symbol"].tolist(), ["S0", "S1"])
        self.assertEqual(result.index.tolist(), [0, 1])
        self.assertEqual(stats["skipped"], 3)
        self.assertEqual(stats["skip_reasons"], {"max_orders_per_run": 3})


if __name__ == "__main__":
    unittest.main()
