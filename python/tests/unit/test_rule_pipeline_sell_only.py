"""ルールシグナルの売りだけの印の読み _is_sell_only の直のテスト（#3408・#1797）。

印の欠け・NaN・pd.NA・列の無い行を False とみなし、その行の BUY を HOLD にしないことを留める。
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.rule_engine.pipeline import _is_sell_only, generate_rule_signals


def _row(**values: Any) -> pd.Series:
    return pd.Series({"symbol": "7203", "best_rule": "rsi_contrarian", **values}, dtype=object)


@pytest.mark.parametrize("value", [True, np.bool_(True), 1])
def test_truthy_flag_is_sell_only(value: Any) -> None:
    assert _is_sell_only(_row(sell_only=value)) is True


@pytest.mark.parametrize("value", [False, np.bool_(False), 0])
def test_falsy_flag_is_not_sell_only(value: Any) -> None:
    assert _is_sell_only(_row(sell_only=value)) is False


@pytest.mark.parametrize("value", [None, float("nan"), np.nan, pd.NA])
def test_missing_flag_is_not_sell_only(value: Any) -> None:
    # bool(nan) は True、bool(pd.NA) は TypeError になる。欠けは印が無いとみなす
    assert _is_sell_only(_row(sell_only=value)) is False


def test_row_without_column_is_not_sell_only() -> None:
    row = _row()
    assert "sell_only" not in row.index
    assert _is_sell_only(row) is False


def test_nan_flag_row_from_frame_is_not_sell_only() -> None:
    # bool 列に欠けが混じると iterrows の行では NaN になる
    df = pd.DataFrame({"symbol": ["A", "B"], "sell_only": [True, None]})
    flags = [_is_sell_only(row) for _, row in df.iterrows()]
    assert flags == [True, False]


def test_buy_on_nan_flag_row_stays_buy_in_signals() -> None:
    effective = pd.DataFrame(
        {
            "symbol": ["NANROW", "FLAGGED"],
            "best_rule": ["rsi_contrarian", "rsi_contrarian"],
            "win_rate": [0.6, 0.6],
            "net_profit": [1000.0, 1000.0],
            "sell_only": [float("nan"), True],
        }
    )
    with (
        patch("src.rule_engine.pipeline.load_effective_rules", return_value=effective),
        patch("src.rule_engine.pipeline._get_today_signal", return_value=(1, 1000.0)),
        patch("src.rule_engine.pipeline.upsert_rule_signal") as upsert,
    ):
        batch = generate_rule_signals("jp", market_data_port=MagicMock())

    by_symbol = {s["symbol"]: s["signal"] for s in batch.signals}
    assert by_symbol == {"NANROW": 1, "FLAGGED": 0}
    # 記録はどちらもルールの判定のまま
    assert [c.args[4] for c in upsert.call_args_list] == [1, 1]
