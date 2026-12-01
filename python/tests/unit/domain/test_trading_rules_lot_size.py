"""domain の get_lot_size の直接のテスト（#2378）。

期待する単元は、本番の MARKET_LOT_SIZE・DEFAULT_LOT_SIZE を import せずに
ここに別に書く。表の書き換えで単元が黙って変わるのを拾うためである。
"""

from __future__ import annotations

import pytest

from src.domain.trading_rules import get_lot_size

# 日本株は100株単位、米国株は1株単位。市場が分からなければ保守側の100株
_JP_LOT = 100
_US_LOT = 1
_CONSERVATIVE_LOT = 100


@pytest.mark.parametrize(
    ("market", "expected"),
    [
        ("jp", _JP_LOT),
        ("us", _US_LOT),
    ],
)
def test_known_market_lowercase(market: str, expected: int) -> None:
    assert get_lot_size(market) == expected


@pytest.mark.parametrize(
    ("market", "expected"),
    [
        ("JP", _JP_LOT),
        ("US", _US_LOT),
        ("Jp", _JP_LOT),
        ("uS", _US_LOT),
    ],
)
def test_known_market_is_case_insensitive(market: str, expected: int) -> None:
    assert get_lot_size(market) == expected


def test_none_market_falls_back_to_conservative_lot() -> None:
    assert get_lot_size(None) == _CONSERVATIVE_LOT


def test_empty_market_falls_back_to_conservative_lot() -> None:
    assert get_lot_size("") == _CONSERVATIVE_LOT


@pytest.mark.parametrize("market", ["hk", "uk", "HK", "jpx", "usa"])
def test_unknown_market_falls_back_to_conservative_lot(market: str) -> None:
    assert get_lot_size(market) == _CONSERVATIVE_LOT
