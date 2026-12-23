"""order_stages の run_short_covers と run_short_entries を直に呼び、枝を1つずつ確かめる（#3848）。"""

from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.trading.brokers.base import OrderSide, OrderType
from src.trading.execution import stats as stats_mod
from src.trading.execution.order_stages import (
    OrderRunInputs,
    run_short_covers,
    run_short_entries,
)
from src.trading.execution.pending import PendingExits
from src.trading.types import CorrelationGateResult, TradingGateStatus

_SIZED = "src.trading.execution.order_stages._sized_entry_qty"


@pytest.fixture(autouse=True)
def _fixed_limits():
    """変動の小ささの線と1回の発注の上限を、設定によらず決める。"""
    with (
        patch("src.trading.execution.entry_sizing.MIN_CHANGE_RATIO", 0.01),
        patch("src.trading.execution.selection.MAX_ORDERS_PER_RUN", 10),
    ):
        yield


def _row(symbol: str, score: float, **kw: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "symbol": symbol,
        "multi_horizon_score": score,
        "effective_buy_threshold": 0.01,
        "effective_sell_threshold": -0.01,
        "diff_ratio": -0.05,
        "current_price": 1000.0,
        "confidence_ratio": 0.9,
    }
    row.update(kw)
    return row


def _inputs(rows: list[dict[str, Any]], *, allowed: bool = True, held=None) -> OrderRunInputs:
    return OrderRunInputs(
        predictions=pd.DataFrame(rows),
        held_symbols=set(held or ()),
        held_or_pending=set(held or ()),
        gate_status=TradingGateStatus(is_allowed=allowed, stop_active=not allowed),
        corr_gate=CorrelationGateResult(
            is_allowed=True, enc=None, enc_threshold=0.0, avg_correlation=None, n_symbols=None
        ),
        risk=MagicMock(),
        lot=100,
        risk_allowed=allowed,
        entry_error=None,
    )


def _sent() -> MagicMock:
    return MagicMock(return_value=(OrderType.MARKET, 0.0, "成行"))


# ---- run_short_covers ----


def test_cover_sends_coverable_qty_and_counts():
    st = stats_mod._new_stats()
    send = _sent()
    pos = [{"symbol": "1111", "qty": 300, "pending_qty": 100}]
    inp = _inputs([_row("1111", 0.02, diff_ratio=0.05)])
    run_short_covers(inp, st, send, PendingExits(), pos, {"1111"})
    args = send.call_args.args
    assert args[1:5] == ("1111", OrderSide.SHORT_COVER, 200, 1000.0)
    assert st["short_orders"] == 1
    assert st["total_turnover"] == 200000.0
    assert st["order_details"][0]["qty"] == 200
    assert st["pending_exit_skipped_symbols"] == []
    assert st["zero_qty_exit_skipped_symbols"] is None


def test_cover_skips_below_buy_threshold():
    st = stats_mod._new_stats()
    send = _sent()
    pos = [{"symbol": "1111", "qty": 100}]
    run_short_covers(_inputs([_row("1111", 0.0)]), st, send, PendingExits(), pos, {"1111"})
    send.assert_not_called()
    assert st["short_orders"] == 0


def test_cover_pending_short_cover_is_skipped_with_step():
    st = stats_mod._new_stats()
    send = _sent()
    pos = [{"symbol": "1111", "qty": 100}]
    pending = PendingExits(covers=frozenset({"1111"}))
    run_short_covers(_inputs([_row("1111", 0.02)]), st, send, pending, pos, {"1111"})
    send.assert_not_called()
    assert st["pending_exit_skipped_symbols"] == [{"symbol": "1111", "step": "short_cover"}]
    assert st["skipped"] == 0
    assert st["errors"] == 0


def test_cover_without_position_records_nothing():
    st = stats_mod._new_stats()
    send = _sent()
    run_short_covers(_inputs([_row("1111", 0.02)]), st, send, PendingExits(), [], {"1111"})
    send.assert_not_called()
    assert st["zero_qty_exit_skipped_symbols"] is None


def test_cover_zero_coverable_qty_records_pending_qty():
    st = stats_mod._new_stats()
    send = _sent()
    pos = [{"symbol": "1111", "qty": 100, "pending_qty": 100}]
    run_short_covers(_inputs([_row("1111", 0.02)]), st, send, PendingExits(), pos, {"1111"})
    send.assert_not_called()
    assert st["zero_qty_exit_skipped_symbols"] == [
        {"symbol": "1111", "step": "short_cover", "qty": 100, "pending_qty": 100}
    ]
    assert st["skipped"] == 0


def test_cover_rejected_is_not_counted():
    st = stats_mod._new_stats()
    send = MagicMock(return_value=None)
    pos = [{"symbol": "1111", "qty": 100}]
    run_short_covers(_inputs([_row("1111", 0.02)]), st, send, PendingExits(), pos, {"1111"})
    send.assert_called_once()
    assert st["short_orders"] == 0
    assert st["order_details"] == []
    assert st["total_turnover"] == 0.0
    assert st["errors"] == 0


def test_cover_exception_counts_error_with_step():
    st = stats_mod._new_stats()
    send = MagicMock(side_effect=RuntimeError("boom"))
    pos = [{"symbol": "1111", "qty": 100}, {"symbol": "2222", "qty": 100}]
    rows = [_row("1111", 0.02), _row("2222", 0.03)]
    run_short_covers(_inputs(rows), st, send, PendingExits(), pos, {"1111", "2222"})
    assert send.call_count == 2  # 1件の例外で後ろの銘柄を止めない
    assert st["errors"] == 2
    assert st["order_exception_symbols"] == [
        {"symbol": "1111", "step": "short_cover"},
        {"symbol": "2222", "step": "short_cover"},
    ]


# ---- run_short_entries ----


def test_entry_sends_in_ascending_score_order():
    st = stats_mod._new_stats()
    send = _sent()
    rows = [_row("A", -0.02), _row("B", -0.08), _row("C", -0.05), _row("D", 0.0)]
    with patch(_SIZED, return_value=100):
        run_short_entries(_inputs(rows), st, send, set(), 0, 10)
    assert [c.args[1] for c in send.call_args_list] == ["B", "C", "A"]
    assert all(c.args[2] == OrderSide.SHORT for c in send.call_args_list)
    assert st["short_orders"] == 3
    assert st["zero_qty_symbols"] == []
    assert st["total_turnover"] == 300000.0


def test_entry_excludes_held_and_short_held():
    st = stats_mod._new_stats()
    send = _sent()
    rows = [_row("A", -0.02), _row("B", -0.03), _row("C", -0.04)]
    with patch(_SIZED, return_value=100):
        run_short_entries(_inputs(rows, held={"A"}), st, send, {"B"}, 0, 10)
    assert [c.args[1] for c in send.call_args_list] == ["C"]


def test_entry_gate_closed_sends_nothing_and_keeps_zero_qty_none():
    st = stats_mod._new_stats()
    send = _sent()
    with patch(_SIZED, return_value=100) as sized:
        run_short_entries(_inputs([_row("A", -0.02)], allowed=False), st, send, set(), 0, 10)
    send.assert_not_called()
    sized.assert_not_called()
    assert st["zero_qty_symbols"] is None
    assert st["skipped"] == 0
    assert st["skip_reasons"] == {}


def test_entry_max_positions_counts_skip():
    st = stats_mod._new_stats()
    send = _sent()
    rows = [_row("A", -0.05), _row("B", -0.02)]
    with patch(_SIZED, return_value=100):
        run_short_entries(_inputs(rows), st, send, set(), 9, 10)
    assert [c.args[1] for c in send.call_args_list] == ["A"]
    assert st["skip_reasons"] == {"max_positions": 1}
    assert st["skipped"] == 1


def test_entry_small_change_counts_min_change():
    st = stats_mod._new_stats()
    send = _sent()
    with patch(_SIZED, return_value=100):
        run_short_entries(_inputs([_row("A", -0.02, diff_ratio=0.001)]), st, send, set(), 0, 10)
    send.assert_not_called()
    assert st["skip_reasons"] == {"min_change": 1}
    assert st["skipped_min_change"] == 1


def test_entry_no_price_counts_no_price():
    st = stats_mod._new_stats()
    send = _sent()
    with patch(_SIZED, return_value=100) as sized:
        run_short_entries(_inputs([_row("A", -0.02, current_price=0.0)]), st, send, set(), 0, 10)
    send.assert_not_called()
    sized.assert_not_called()
    assert st["skip_reasons"] == {"no_price": 1}


def test_entry_low_confidence_counts_low_confidence():
    st = stats_mod._new_stats()
    send = _sent()
    with patch(_SIZED, return_value=100) as sized:
        run_short_entries(_inputs([_row("A", -0.02, confidence_ratio=0.3)]), st, send, set(), 0, 10)
    send.assert_not_called()
    sized.assert_not_called()
    assert st["skip_reasons"] == {"low_confidence": 1}


def test_entry_passes_split_ratio_and_short_side_to_sizing():
    st = stats_mod._new_stats()
    send = _sent()
    with patch(_SIZED, return_value=200) as sized:
        run_short_entries(_inputs([_row("A", -0.02, confidence_ratio=0.6)]), st, send, set(), 0, 10)
    assert sized.call_args.args[5] == 0.5
    assert sized.call_args.kwargs == {"side": "short"}
    assert send.call_args.args[1:7] == ("A", OrderSide.SHORT, 200, 1000.0, "ショート", 0.5)


def test_entry_zero_qty_does_not_send():
    st = stats_mod._new_stats()
    send = _sent()
    with patch(_SIZED, return_value=0):
        run_short_entries(_inputs([_row("A", -0.02)]), st, send, set(), 0, 10)
    send.assert_not_called()
    assert st["short_orders"] == 0


def test_entry_rejected_does_not_use_position_slot():
    st = stats_mod._new_stats()
    send = MagicMock(side_effect=[None, (OrderType.MARKET, 0.0, "成行")])
    rows = [_row("A", -0.05), _row("B", -0.02)]
    with patch(_SIZED, return_value=100):
        run_short_entries(_inputs(rows), st, send, set(), 9, 10)
    assert [c.args[1] for c in send.call_args_list] == ["A", "B"]
    assert st["short_orders"] == 1
    assert st["order_details"][0]["symbol"] == "B"
    assert "max_positions" not in st["skip_reasons"]


def test_entry_exception_counts_error_with_step_short():
    st = stats_mod._new_stats()
    send = MagicMock(side_effect=[RuntimeError("boom"), (OrderType.MARKET, 0.0, "成行")])
    rows = [_row("A", -0.05), _row("B", -0.02)]
    with patch(_SIZED, return_value=100):
        run_short_entries(_inputs(rows), st, send, set(), 0, 10)
    assert st["errors"] == 1
    assert st["order_exception_symbols"] == [{"symbol": "A", "step": "short"}]
    assert st["short_orders"] == 1
