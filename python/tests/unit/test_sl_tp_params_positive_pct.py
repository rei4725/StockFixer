"""ユニットテスト: positive_pct_param を直に呼び、SL/TP の率の枝を確かめる（#3482）

鍵の欠けと None は黙って None、0・負・無限・NaN は WARNING を出して None、
有限の正の数（float・整数・数の文字）は float で返す。
数に直せない文字の振る舞いは、ここでは決めない。
"""

import unittest

from src.trading.sl_tp_params import positive_pct_param

_LOGGER = "src.trading.sl_tp_params"
_LABEL = "SL/TP"
_KEY = "stop_loss_pct"


class TestMissingOrNoneIsSilent(unittest.TestCase):
    def test_missing_key_returns_none_without_warning(self):
        with self.assertNoLogs(_LOGGER, level="WARNING"):
            self.assertIsNone(positive_pct_param({}, _KEY, _LABEL))

    def test_none_value_returns_none_without_warning(self):
        with self.assertNoLogs(_LOGGER, level="WARNING"):
            self.assertIsNone(positive_pct_param({_KEY: None}, _KEY, _LABEL))


class TestNotPositiveFiniteWarns(unittest.TestCase):
    def _assert_warns_none(self, value, shown):
        with self.assertLogs(_LOGGER, level="WARNING") as logs:
            self.assertIsNone(positive_pct_param({_KEY: value}, _KEY, _LABEL))
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelname, "WARNING")
        message = logs.records[0].getMessage()
        self.assertIn(f"[{_LABEL}]", message)
        self.assertIn(f"{_KEY}={shown} は有限の正の数でない", message)

    def test_zero(self):
        self._assert_warns_none(0, "0.0")

    def test_negative(self):
        self._assert_warns_none(-0.03, "-0.03")

    def test_positive_infinity(self):
        self._assert_warns_none(float("inf"), "inf")

    def test_negative_infinity(self):
        self._assert_warns_none(float("-inf"), "-inf")

    def test_nan(self):
        self._assert_warns_none(float("nan"), "nan")


class TestPositiveFiniteReturnsFloat(unittest.TestCase):
    def _assert_returns(self, value, expected):
        with self.assertNoLogs(_LOGGER, level="WARNING"):
            result = positive_pct_param({_KEY: value}, _KEY, _LABEL)
        self.assertIsInstance(result, float)
        self.assertEqual(result, expected)

    def test_float(self):
        self._assert_returns(0.03, 0.03)

    def test_int(self):
        self._assert_returns(1, 1.0)

    def test_numeric_string(self):
        self._assert_returns("0.05", 0.05)

    def test_reads_only_given_key(self):
        params = {"take_profit_pct": 0.08, _KEY: 0.02}
        self.assertEqual(positive_pct_param(params, "take_profit_pct", _LABEL), 0.08)


if __name__ == "__main__":
    unittest.main()
