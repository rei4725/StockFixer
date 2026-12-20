"""order_gate_trend.key_status の単体テスト（#3755）。"""

import pytest

from src.reporting.order_gate_trend import key_status

_KEY = "placed_orders"


def test_missing_key():
    # 別の鍵がリストでも、見る鍵が無ければ missing
    assert key_status({"date": "2026-12-15", "placed_buy_symbols": []}, _KEY) == "missing"


def test_null_value():
    assert key_status({_KEY: None}, _KEY) == "null"


@pytest.mark.parametrize("value", [[], [{"symbol": "7203"}]])
def test_list_value(value):
    assert key_status({_KEY: value}, _KEY) == "list"


@pytest.mark.parametrize("value", [0, 3, "", "7203", {"symbol": "7203"}])
def test_non_list_value_is_null(value):
    assert key_status({_KEY: value}, _KEY) == "null"
