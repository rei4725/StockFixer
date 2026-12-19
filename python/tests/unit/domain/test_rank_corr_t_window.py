"""domain の rank_corr_t_window の readable_rank_corr_t の直接のテスト（#3706）。

t が無い・取引日の数が分からない・線の手前・線ちょうど（int と float）・負の t の枝を
1つずつ確かめる。線の値は MIN_RANK_CORR_T_TRADING_DAYS を import して境の前後を作る。
"""

from __future__ import annotations

from typing import Optional

import pytest

from src.domain.rank_corr_t_window import (
    MIN_RANK_CORR_T_TRADING_DAYS,
    readable_rank_corr_t,
)


def test_t_none_returns_none() -> None:
    assert readable_rank_corr_t(None, MIN_RANK_CORR_T_TRADING_DAYS) is None


def test_trading_days_none_returns_none() -> None:
    assert readable_rank_corr_t(2.5, None) is None


def test_both_none_returns_none() -> None:
    assert readable_rank_corr_t(None, None) is None


@pytest.mark.parametrize(
    ("t_stat", "n_trading_days", "expected"),
    [
        # 線の1日手前（今は4日）は空にする
        (2.5, MIN_RANK_CORR_T_TRADING_DAYS - 1, None),
        # 線ちょうど（今は5日）は t をそのまま返す
        (2.5, MIN_RANK_CORR_T_TRADING_DAYS, 2.5),
        # float の数（5.0）でも線ちょうどは t をそのまま返す
        (2.5, float(MIN_RANK_CORR_T_TRADING_DAYS), 2.5),
        # 線の先（6日）も t をそのまま返す
        (2.5, MIN_RANK_CORR_T_TRADING_DAYS + 1, 2.5),
        # 負の t は符号を変えずにそのまま返す
        (-1.75, MIN_RANK_CORR_T_TRADING_DAYS, -1.75),
        # 負の t でも線の手前なら空にする
        (-1.75, MIN_RANK_CORR_T_TRADING_DAYS - 1, None),
    ],
    ids=[
        "below_line_none",
        "at_line_int_keeps_t",
        "at_line_float_keeps_t",
        "above_line_keeps_t",
        "negative_t_kept",
        "negative_t_below_line_none",
    ],
)
def test_trading_days_line(t_stat: float, n_trading_days: float, expected: Optional[float]) -> None:
    assert readable_rank_corr_t(t_stat, n_trading_days) == expected


def test_line_value_is_one_week() -> None:
    # 線は1週の取引日（#3510）。手前の境が4日・ちょうどが5日であることを固める
    assert MIN_RANK_CORR_T_TRADING_DAYS == 5
