"""reporting/json_reports の欠けを pd.NA にする部品のテスト（#2860）。

置き換えの前の promotion_gate_trend・backtest_promotion_trend の _number・_flag・_text と、
order_gate_trend の _text と同じ値を返すことを留める。
"""

import math
from typing import Any

import pandas as pd
import pytest

from src.reporting.json_reports import bool_or_na, number_or_na, text_or_na


def _old_number(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return pd.NA
    return value


def _old_flag(value: Any) -> Any:
    return value if isinstance(value, bool) else pd.NA


def _old_text(value: Any) -> Any:
    return value if isinstance(value, str) else pd.NA


_CASES: list[Any] = [True, False, 0, 3, -2, 1.5, 0.0, math.inf, "1.0", "", "x", None, [1], {}]


def _same(a: Any, b: Any) -> bool:
    if a is pd.NA or b is pd.NA:
        return a is b
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return type(a) is type(b) and a == b


@pytest.mark.parametrize("value", _CASES + [math.nan])
def test_number_or_na_matches_old_number(value):
    assert _same(number_or_na(value), _old_number(value))


@pytest.mark.parametrize("value", _CASES + [math.nan])
def test_bool_or_na_matches_old_flag(value):
    assert _same(bool_or_na(value), _old_flag(value))


@pytest.mark.parametrize("value", _CASES + [math.nan])
def test_text_or_na_matches_old_text(value):
    assert _same(text_or_na(value), _old_text(value))


def test_number_or_na_keeps_int_as_int():
    result = number_or_na(3)
    assert result == 3
    assert type(result) is int


def test_number_or_na_values():
    assert number_or_na(1.5) == 1.5
    assert type(number_or_na(1.5)) is float
    assert math.isnan(number_or_na(math.nan))
    assert number_or_na(True) is pd.NA
    assert number_or_na(False) is pd.NA
    assert number_or_na("1.0") is pd.NA
    assert number_or_na(None) is pd.NA
    assert number_or_na([1]) is pd.NA


def test_bool_or_na_values():
    assert bool_or_na(True) is True
    assert bool_or_na(False) is False
    assert bool_or_na(1) is pd.NA
    assert bool_or_na(0) is pd.NA
    assert bool_or_na(1.0) is pd.NA
    assert bool_or_na(math.nan) is pd.NA
    assert bool_or_na("true") is pd.NA
    assert bool_or_na(None) is pd.NA
    assert bool_or_na([True]) is pd.NA


def test_text_or_na_values():
    assert text_or_na("abc") == "abc"
    assert text_or_na("") == ""
    assert text_or_na(True) is pd.NA
    assert text_or_na(1) is pd.NA
    assert text_or_na(1.5) is pd.NA
    assert text_or_na(math.nan) is pd.NA
    assert text_or_na(None) is pd.NA
    assert text_or_na(["a"]) is pd.NA
