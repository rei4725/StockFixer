"""相場の指標の列の欠けと止まりの控えを直に確かめるテスト（#3407）"""

import logging

import numpy as np
import pandas as pd
import pytest
from pandas.tseries.offsets import BDay

from config.settings import STALE_BARS_MAX_WEEKDAYS
from src.domain.types import MacroMissingSkip, MacroStaleSkip
from src.market_data.macro_join import (
    macro_columns_unusable,
    reset_macro_skips,
    take_macro_skips,
)

_LOGGER = "src.market_data.macro_join"
_LAST_BAR = pd.Timestamp("2026-10-21")  # 水曜
# 平日で線を1日超えて古い日（線は設定の値を読む）
_OUTSIDE = (_LAST_BAR - BDay(STALE_BARS_MAX_WEEKDAYS + 1)).strftime("%Y-%m-%d")
_CROSS = ("vix_close", "usdjpy_close", "tnx_close")
_ADDITIONAL = ("sp500_close", "dxy_close", "gold_close")


@pytest.fixture(autouse=True)
def _clean_skips():
    """モジュールの控えをほかのテストへ持ち越さない"""
    reset_macro_skips()
    yield
    reset_macro_skips()


def _frame(columns: dict[str, str]) -> pd.DataFrame:
    """列ごとの最後の日までを値で埋め、その後を NaN にした表"""
    dates = pd.bdate_range("2026-10-01", _LAST_BAR)
    return pd.DataFrame(
        {
            c: [1.0 if d <= pd.Timestamp(last) else np.nan for d in dates]
            for c, last in columns.items()
        },
        index=dates,
    )


def _frames(drop: tuple[str, ...] = (), **stale: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    last = _LAST_BAR.strftime("%Y-%m-%d")
    cross = {c: stale.get(c, last) for c in _CROSS if c not in drop}
    additional = {c: stale.get(c, last) for c in _ADDITIONAL if c not in drop}
    return _frame(cross), _frame(additional)


def _warnings(caplog) -> list[str]:
    return [
        r.getMessage() for r in caplog.records if r.name == _LOGGER and r.levelno == logging.WARNING
    ]


def test_missing_and_stale_records_only_missing(caplog):
    """欠けと止まりが重なる銘柄は欠けだけを控える（101-110行で返り、111行へ進まない）"""
    cross, additional = _frames(drop=("tnx_close",), gold_close=_OUTSIDE)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert macro_columns_unusable(cross, additional, _LAST_BAR, "jp", "7203") is True

    assert take_macro_skips() == (
        [],
        [MacroMissingSkip("jp", "7203", ["tnx_close"])],
    )
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "欠けた" in warnings[0] and "jp/7203" in warnings[0]


def test_stale_only_records_stale(caplog):
    """欠けが無く止まった列だけなら止まりを控える（111-121行）"""
    cross, additional = _frames(gold_close=_OUTSIDE)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert macro_columns_unusable(cross, additional, _LAST_BAR, "us", "AAPL") is True

    assert take_macro_skips() == (
        [MacroStaleSkip("us", "AAPL", {"gold_close": _OUTSIDE})],
        [],
    )
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "止まった" in warnings[0] and "us/AAPL" in warnings[0]


def test_whole_and_fresh_records_nothing(caplog):
    """欠けも止まりも無ければ False で、控えも WARNING も無い（122行）"""
    cross, additional = _frames()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert macro_columns_unusable(cross, additional, _LAST_BAR, "jp", "7203") is False

    assert take_macro_skips() == ([], [])
    assert _warnings(caplog) == []


def test_same_symbol_twice_keeps_one_and_take_empties(caplog):
    """同じ銘柄の2回目は上書きで1件だけ残り、take の後は空になる"""
    first_cross, first_additional = _frames(gold_close=_OUTSIDE)
    second_cross, second_additional = _frames(dxy_close=_OUTSIDE)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        macro_columns_unusable(first_cross, first_additional, _LAST_BAR, "jp", "7203")
        macro_columns_unusable(second_cross, second_additional, _LAST_BAR, "jp", "7203")

    assert take_macro_skips() == (
        [MacroStaleSkip("jp", "7203", {"dxy_close": _OUTSIDE})],
        [],
    )
    assert take_macro_skips() == ([], [])
    assert len(_warnings(caplog)) == 2


def test_same_symbol_missing_twice_keeps_one():
    """欠けの控えも同じ銘柄の2回目で上書きされる"""
    macro_columns_unusable(None, None, _LAST_BAR, "jp", "7203")
    cross, additional = _frames(drop=("vix_close",))
    macro_columns_unusable(cross, additional, _LAST_BAR, "jp", "7203")

    assert take_macro_skips() == ([], [MacroMissingSkip("jp", "7203", ["vix_close"])])


def test_reset_empties_both_skips():
    """reset_macro_skips の後は欠けと止まりの控えが両方とも空になる"""
    macro_columns_unusable(None, None, _LAST_BAR, "jp", "7203")
    cross, additional = _frames(vix_close=_OUTSIDE)
    macro_columns_unusable(cross, additional, _LAST_BAR, "us", "AAPL")

    reset_macro_skips()

    assert take_macro_skips() == ([], [])
