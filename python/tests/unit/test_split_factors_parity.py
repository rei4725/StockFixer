"""reporting と trading に写して置いた2つの _split_factors が同じ値を返すことのテスト（#3250）

月報の紙の往復の表（reporting/paper_roundtrips.py）と損益曲線・約定のたどり直し
（trading/paper_cash_events.py）は、BC をまたいで import しないため同じ関数を別々に持つ。
片方だけ直されて往復の損益と評価額が食い違わないよう、同じ入力で同じ値を返すことを留める。
"""

import pandas as pd
import pytest

from src.reporting.paper_roundtrips import _split_factors as roundtrips_split_factors
from src.trading.paper_cash_events import _split_factors as cash_events_split_factors

_IMPLEMENTATIONS = [roundtrips_split_factors, cash_events_split_factors]


def _splits_with_invalid_ratios() -> pd.Series:
    """比 2.0 と 3.0 の分割2回に、0.0・-1.0・数でない値を後の日に混ぜた Series"""
    return pd.Series(
        [2.0, 3.0, 0.0, -1.0, "not-a-number"],
        index=pd.to_datetime(
            ["2026-03-01", "2026-06-01", "2026-08-01", "2026-08-02", "2026-08-03"]
        ),
        dtype=object,
    )


_DAYS_AND_EXPECTED = [
    (pd.Timestamp("2026-02-01"), 6.0),  # 1回目より前: 2.0 * 3.0
    (pd.Timestamp("2026-03-01"), 3.0),  # 1回目の日ちょうど: > なので 1回目は数えない
    (pd.Timestamp("2026-04-01"), 3.0),  # 2回の間
    (pd.Timestamp("2026-07-01"), 1.0),  # 2回目より後: 0 以下・数でない比は外れて 1.0
]


def test_both_split_factors_return_same_values_and_drop_invalid_ratios() -> None:
    factors = [make(_splits_with_invalid_ratios()) for make in _IMPLEMENTATIONS]
    for day, expected in _DAYS_AND_EXPECTED:
        values = [factor(day) for factor in factors]
        assert values == [pytest.approx(expected)] * len(factors), day
        assert values[0] == values[1], day


@pytest.mark.parametrize("splits", [None, pd.Series([], dtype=float)])
def test_both_split_factors_return_one_for_none_and_empty(splits) -> None:
    for make in _IMPLEMENTATIONS:
        factor = make(splits)
        for day, _ in _DAYS_AND_EXPECTED:
            assert factor(day) == 1.0
