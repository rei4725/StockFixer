"""紙の評価額の _capped_qty を直に呼んで、枝ごとに確かめる（#3604）。

SELL は持ち分までで切り（#1899）、持ち分は分割の比で直した株数で数える（#899）。
SHORT・SHORT_COVER は持ち分に触れない。
"""

import logging

import pytest

from src.trading.brokers.base import OrderSide
from src.trading.paper_equity_series import _capped_qty

_LOGGER = "src.trading.paper_equity_series"
_KEY = ("jp", "7203")


def _warnings(caplog):
    return [r for r in caplog.records if r.name == _LOGGER and r.levelno == logging.WARNING]


@pytest.mark.parametrize("factor", [1.0, 2.0])
def test_buy_returns_qty_and_adds_split_adjusted_holdings(factor, caplog):
    """BUY は株数をそのまま返し、持ち分に qty * factor を足す"""
    long_qty = {_KEY: 10.0}

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        got = _capped_qty(int(OrderSide.BUY), 100, factor, _KEY, long_qty)

    assert got == 100.0
    assert long_qty[_KEY] == 10.0 + 100 * factor
    assert not _warnings(caplog)


def test_sell_within_holdings_returns_qty_without_warning(caplog):
    """持ち分の内の SELL は株数をそのまま返し、WARNING を出さない"""
    long_qty = {_KEY: 100.0}

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        got = _capped_qty(int(OrderSide.SELL), 40, 1.0, _KEY, long_qty)

    assert got == 40.0
    assert long_qty[_KEY] == 60.0
    assert not _warnings(caplog)


def test_sell_over_holdings_caps_at_split_adjusted_held_and_warns_once(caplog):
    """持ち分を超える SELL は、持ち分を分割の比で割った株数までを返し、WARNING を1回出す"""
    long_qty = {_KEY: 200.0}

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        got = _capped_qty(int(OrderSide.SELL), 300, 2.0, _KEY, long_qty)

    assert got == 100.0
    assert long_qty[_KEY] == 0.0
    assert len(_warnings(caplog)) == 1


def test_sell_without_holdings_returns_zero(caplog):
    """持ち分の無い銘柄の SELL は 0 を返し、持ち分は 0 のまま"""
    long_qty: dict[tuple[str, str], float] = {}

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        got = _capped_qty(int(OrderSide.SELL), 50, 1.0, _KEY, long_qty)

    assert got == 0.0
    assert long_qty[_KEY] == 0.0
    assert len(_warnings(caplog)) == 1


def test_sell_out_split_adjusted_holdings_returns_to_zero(caplog):
    """割り切れない比（3株を1株に併合）で直した持ち分を売り切ると、丸めの6桁で 0 に戻る"""
    long_qty: dict[tuple[str, str], float] = {}
    factor = 1.0 / 3.0
    _capped_qty(int(OrderSide.BUY), 100, factor, _KEY, long_qty)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        got = _capped_qty(int(OrderSide.SELL), 100, factor, _KEY, long_qty)

    assert got == 100.0
    assert long_qty[_KEY] == 0.0
    assert not _warnings(caplog)


@pytest.mark.parametrize("side", [OrderSide.SHORT, OrderSide.SHORT_COVER])
def test_short_sides_return_qty_and_leave_holdings(side, caplog):
    """SHORT・SHORT_COVER は株数をそのまま返し、long_qty の dict を変えない"""
    other = ("us", "AAPL")
    long_qty = {_KEY: 30.0, other: 5.0}
    before = dict(long_qty)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        got = _capped_qty(int(side), 70, 2.0, _KEY, long_qty)

    assert got == 70.0
    assert long_qty == before
    assert not _warnings(caplog)
