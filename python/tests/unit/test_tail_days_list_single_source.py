"""日の一覧の tail_days が order_sector_cap_trend の1つに寄っていることを確かめる（#3442）。"""

import pytest

from src.reporting import order_sector_cap_trend, rule_zero_qty_trend
from src.reporting.order_sector_cap_trend import SectorCapDay
from src.reporting.rule_zero_qty_trend import ZeroQtyDay, ZeroQtyRow


def _old_tail_days(days: list, n: int | None) -> list:
    """直す前の2つの写しの本文（型の注釈のほかは同じだった）。"""
    if not n or n <= 0:
        return list(days)
    return list(days[-n:])


def _sector_cap_days() -> list[SectorCapDay]:
    return [
        SectorCapDay(date="2026-12-01", by_sector={"bank": 1}),
        SectorCapDay(date="2026-12-02", by_sector={}),
        SectorCapDay(date="2026-12-03", by_sector={"tech": 2, "bank": 1}),
    ]


def _zero_qty_days() -> list[ZeroQtyDay]:
    row = ZeroQtyRow(
        symbol="7203", reason="lot", price=1.0, lot_cost=100.0, budget=50.0, sized_qty=0
    )
    return [
        ZeroQtyDay(date="2026-12-01", rows=(row,)),
        ZeroQtyDay(date="2026-12-02", rows=()),
        ZeroQtyDay(date="2026-12-03", rows=(row, row)),
    ]


def test_rule_zero_qty_tail_days_is_the_order_sector_cap_one() -> None:
    assert rule_zero_qty_trend.tail_days is order_sector_cap_trend.tail_days


@pytest.mark.parametrize("make_days", [_sector_cap_days, _zero_qty_days])
@pytest.mark.parametrize("n", [None, 0, -1, 1, 2, 3, 10])
def test_tail_days_returns_same_days_as_before(make_days, n: int | None) -> None:
    days = make_days()
    for module in (order_sector_cap_trend, rule_zero_qty_trend):
        got = module.tail_days(days, n)
        assert got == _old_tail_days(days, n)
        assert got is not days


def test_tail_days_boundary_values() -> None:
    days = _zero_qty_days()
    dates = [d.date for d in days]
    assert [d.date for d in rule_zero_qty_trend.tail_days(days, None)] == dates
    assert [d.date for d in rule_zero_qty_trend.tail_days(days, 0)] == dates
    assert [d.date for d in rule_zero_qty_trend.tail_days(days, -2)] == dates
    assert [d.date for d in rule_zero_qty_trend.tail_days(days, 1)] == ["2026-12-03"]
    assert [d.date for d in rule_zero_qty_trend.tail_days(days, 10)] == dates
