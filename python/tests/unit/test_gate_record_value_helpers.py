"""ゲートの値を記録に写す _int_or_none と _float_or_none を gate_record で直接確かめる（#2677）。

8:50（entry_gates）と 16:30（rule_execution）の記録はどちらもこの1か所の関数を使う。
"""

import unittest

from src.trading.execution import entry_gates, gate_record
from src.trading.execution.gate_record import _float_or_none, _int_or_none


class TestIntOrNone(unittest.TestCase):
    def test_int_is_returned_as_int(self) -> None:
        self.assertEqual(_int_or_none(3), 3)
        self.assertEqual(_int_or_none(0), 0)
        self.assertIs(type(_int_or_none(3)), int)

    def test_bool_is_none(self) -> None:
        self.assertIsNone(_int_or_none(True))
        self.assertIsNone(_int_or_none(False))

    def test_none_is_none(self) -> None:
        self.assertIsNone(_int_or_none(None))

    def test_str_is_none(self) -> None:
        self.assertIsNone(_int_or_none("3"))
        self.assertIsNone(_int_or_none(""))

    def test_float_is_none(self) -> None:
        self.assertIsNone(_int_or_none(3.0))


class TestFloatOrNone(unittest.TestCase):
    def test_int_is_returned_as_float(self) -> None:
        self.assertEqual(_float_or_none(3), 3.0)
        self.assertIs(type(_float_or_none(3)), float)
        self.assertIs(type(_float_or_none(0)), float)

    def test_float_is_returned(self) -> None:
        self.assertEqual(_float_or_none(-0.025), -0.025)
        self.assertIs(type(_float_or_none(1.5)), float)

    def test_bool_is_none(self) -> None:
        self.assertIsNone(_float_or_none(True))
        self.assertIsNone(_float_or_none(False))

    def test_none_is_none(self) -> None:
        self.assertIsNone(_float_or_none(None))

    def test_str_is_none(self) -> None:
        self.assertIsNone(_float_or_none("0.5"))
        self.assertIsNone(_float_or_none(""))


class TestSingleDefinition(unittest.TestCase):
    def test_entry_gates_uses_gate_record_function(self) -> None:
        self.assertIs(entry_gates._int_or_none, gate_record._int_or_none)

    def test_rule_execution_uses_gate_record_functions(self) -> None:
        from src.trading import rule_execution

        self.assertIs(rule_execution._int_or_none, gate_record._int_or_none)
        self.assertIs(rule_execution._float_or_none, gate_record._float_or_none)


if __name__ == "__main__":
    unittest.main()
