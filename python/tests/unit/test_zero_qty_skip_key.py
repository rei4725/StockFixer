"""zero_qty_skip_key の理由の文から鍵への写しを直に確かめる（#2931）。"""

import pytest

from src.trading.position_size_reason import zero_qty_skip_key, zero_size_reason


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("price<=0", "zero_qty_price"),
        ("kelly<=0 kelly=0.000", "zero_qty_kelly"),
        ("単元未満 投資額=50000 1単元の代金=100000 lot=100", "zero_qty_under_lot"),
        ("縮小で単元割れ base_qty=150 lot=100 dd=0.50", "zero_qty_scaled"),
    ],
)
def test_known_reason_prefix_maps_to_key(reason: str, expected: str) -> None:
    assert zero_qty_skip_key(reason) == expected


@pytest.mark.parametrize("reason", [None, 0, 1.5, "", "知らない理由"])
def test_unknown_reason_falls_back_to_zero_qty(reason: object) -> None:
    assert zero_qty_skip_key(reason) == "zero_qty"


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"kelly": 0.1, "invest_amount": 100000.0, "price": 0.0, "base_qty": 0, "lot": 100},
            "zero_qty_price",
        ),
        (
            {"kelly": 0.0, "invest_amount": 0.0, "price": 1000.0, "base_qty": 0, "lot": 100},
            "zero_qty_kelly",
        ),
        (
            {
                "kelly": 0.1,
                "invest_amount": 50000.0,
                "price": 1000.0,
                "base_qty": 50,
                "lot": 100,
            },
            "zero_qty_under_lot",
        ),
        (
            {
                "kelly": 0.1,
                "invest_amount": 150000.0,
                "price": 1000.0,
                "base_qty": 150,
                "lot": 100,
            },
            "zero_qty_scaled",
        ),
    ],
)
def test_zero_size_reason_round_trips_to_key(kwargs: dict, expected: str) -> None:
    reason = zero_size_reason(scales={"confidence": 1.0, "dd": 0.5}, **kwargs)
    assert zero_qty_skip_key(reason) == expected
