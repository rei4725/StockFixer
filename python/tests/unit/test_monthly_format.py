"""月報の数の書き方（reporting/monthly_format.py）の出力を固定する（#2314）。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.reporting.monthly_format import _f2, _pct, _pt, _value, _yen


@pytest.mark.parametrize(
    ("val", "expected"),
    [
        (None, "N/A"),
        (0.0, "0.00%"),
        (-0.0123, "-1.23%"),
        (0.0123, "1.23%"),
        (0.123456, "12.35%"),
    ],
)
def test_pct(val, expected):
    assert _pct(val) == expected


@pytest.mark.parametrize(
    ("val", "expected"),
    [
        (None, "N/A"),
        (0.0, "+0.00pt"),
        (-0.0123, "-1.23pt"),
        (0.0123, "+1.23pt"),
        (0.123456, "+12.35pt"),
    ],
)
def test_pt(val, expected):
    assert _pt(val) == expected


@pytest.mark.parametrize(
    ("val", "expected"),
    [
        (None, "N/A"),
        (0.0, "0.00"),
        (-1.234, "-1.23"),
        (1.5, "1.50"),
        (0.126, "0.13"),
    ],
)
def test_f2(val, expected):
    assert _f2(val) == expected


@pytest.mark.parametrize(
    ("val", "expected"),
    [
        (0, "0"),
        (999.6, "1,000"),
        (1234567.4, "1,234,567"),
        (-1234567.4, "-1,234,567"),
    ],
)
def test_yen(val, expected):
    assert _yen(val) == expected


def _value_before(value):
    """置き換えの前の monthly_paper_weeks・monthly_rule_accuracy の _value の本文（#2841）。"""
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


@pytest.mark.parametrize(
    "val",
    [None, 0.0, -0.0123, 1.5, 0, 7, -3, float("nan"), np.float64(0.25), np.float64("nan")],
)
def test_value_matches_before(val):
    got = _value(val)
    expected = _value_before(val)
    assert got == expected
    assert type(got) is type(expected)
