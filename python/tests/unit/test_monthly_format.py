"""月報の数の書き方（reporting/monthly_format.py）の出力を固定する（#2314）。"""

from __future__ import annotations

import pytest

from src.reporting.monthly_format import _f2, _pct, _pt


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
