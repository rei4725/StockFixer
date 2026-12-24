"""order_stages の run_exit_sells を直に呼び、枝を1つずつ確かめる（#3849）。"""

from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.trading.brokers.base import OrderSide, OrderType
from src.trading.execution import stats as stats_mod
from src.trading.execution.order_stages import OrderRunInputs, run_exit_sells
from src.trading.execution.pending import PendingExits
from src.trading.execution.selection import _select_buy_signals
from src.trading.types import CorrelationGateResult, TradingGateStatus

from . import test_order_corr_gate_pending as gate_helpers

_CANCEL = "src.trading.execution.order_stages._cancel_pending_limit_sells"
_ML_EXIT = "src.trading.execution.order_stages._compute_ml_exit_signals"
_SELECT = "src.trading.execution.order_stages._select_buy_signals"


@pytest.fixture(autouse=True)
def _fixed_limits():
    """変動の小ささの線を、設定によらず決める。"""
    with patch("src.trading.execution.entry_sizing.MIN_CHANGE_RATIO", 0.01):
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


def _inputs(rows: list[dict[str, Any]], held: set[str]) -> OrderRunInputs:
    return OrderRunInputs(
        predictions=pd.DataFrame(rows),
        held_symbols=set(held),
        held_or_pending=set(held),
        gate_status=TradingGateStatus(is_allowed=True, stop_active=False),
        corr_gate=CorrelationGateResult(
            is_allowed=True, enc=None, enc_threshold=0.0, avg_correlation=None, n_symbols=None
        ),
        risk=MagicMock(),
        lot=100,
        risk_allowed=True,
        entry_error=None,
    )


def _sent() -> MagicMock:
    return MagicMock(return_value=(OrderType.MARKET, 0.0, "成行"))


def _broker(positions: list[dict[str, Any]]) -> MagicMock:
    broker = MagicMock()
    broker.get_positions.return_value = positions
    return broker


def _run(
    inp: OrderRunInputs,
    broker: MagicMock,
    st: Any,
    send: MagicMock,
    *,
    pending: PendingExits | None = None,
    sl_tp: set[str] | None = None,
    exit_model: Any = None,
    exited: set[str] | None = None,
) -> tuple[PendingExits, PendingExits, set[str]]:
    given = pending if pending is not None else PendingExits()
    out = set() if exited is None else exited
    got = run_exit_sells(inp, broker, st, send, sl_tp or set(), exit_model, lambda: given, out)
    return got, given, out


def test_sell_signal_sends_all_shares_and_adds_exited():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker([{"symbol": "1111.T", "qty": 300}])
    got, given, exited = _run(_inputs([_row("1111", -0.02)], {"1111"}), broker, st, send)
    assert got is given
    assert send.call_args.args[1:6] == ("1111", OrderSide.SELL, 300, 1000.0, "売り")
    assert st["sell_orders"] == 1
    assert st["total_turnover"] == 300000.0
    assert st["order_details"][0]["qty"] == 300
    assert exited == {"1111"}
    assert st["pending_exit_skipped_symbols"] == []
    assert st["zero_qty_exit_skipped_symbols"] == []


def test_above_sell_threshold_and_not_held_are_not_sold():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker([{"symbol": "1111", "qty": 100}])
    rows = [_row("1111", 0.0), _row("2222", -0.05)]
    _, _, exited = _run(_inputs(rows, {"1111"}), broker, st, send)
    send.assert_not_called()
    broker.get_positions.assert_not_called()
    assert exited == set()
    assert st["zero_qty_exit_skipped_symbols"] is None
    assert st["pending_exit_skipped_symbols"] == []


def test_sl_tp_triggered_symbol_is_excluded():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker([{"symbol": "1111", "qty": 100}, {"symbol": "2222", "qty": 100}])
    rows = [_row("1111", -0.02), _row("2222", -0.02)]
    _, _, exited = _run(_inputs(rows, {"1111", "2222"}), broker, st, send, sl_tp={"1111"})
    assert [c.args[1] for c in send.call_args_list] == ["2222"]
    assert exited == {"2222"}


def test_ml_exit_symbol_is_sold_above_threshold():
    st = stats_mod._new_stats()
    send = _sent()
    model = object()
    broker = _broker([{"symbol": "1111", "qty": 100}, {"symbol": "2222", "qty": 100}])
    rows = [_row("1111", 0.0), _row("2222", 0.0)]
    with patch(_ML_EXIT, return_value={"1111"}) as ml:
        _, _, exited = _run(_inputs(rows, {"1111"}), broker, st, send, exit_model=model)
    assert ml.call_args.args[1] is model
    assert list(ml.call_args.args[0]["symbol"]) == ["1111"]  # 保有の行だけ渡す
    assert [c.args[1] for c in send.call_args_list] == ["1111"]
    assert exited == {"1111"}


def test_no_exit_model_skips_ml_exit():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker([{"symbol": "1111", "qty": 100}])
    with patch(_ML_EXIT, return_value={"1111"}) as ml:
        _run(_inputs([_row("1111", 0.0)], {"1111"}), broker, st, send)
    ml.assert_not_called()
    send.assert_not_called()


def test_pending_sell_not_cancelled_is_skipped_with_step():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker([{"symbol": "1111", "qty": 100}])
    pending = PendingExits(sells=frozenset({"1111"}))
    with patch(_CANCEL, return_value=False) as cancel:
        got, _, exited = _run(
            _inputs([_row("1111", -0.02)], {"1111"}), broker, st, send, pending=pending
        )
    assert cancel.call_args.args == (broker, "1111", pending, "予想の売り")
    send.assert_not_called()
    broker.get_positions.assert_not_called()
    assert got is pending
    assert exited == set()
    assert st["pending_exit_skipped_symbols"] == [{"symbol": "1111", "step": "sell"}]
    assert st["skipped"] == 0
    assert st["errors"] == 0


def test_pending_sell_cancelled_sends_todays_sell():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker([{"symbol": "1111", "qty": 100}])
    pending = PendingExits(sells=frozenset({"1111"}))
    with patch(_CANCEL, return_value=True):
        _, _, exited = _run(
            _inputs([_row("1111", -0.02)], {"1111"}), broker, st, send, pending=pending
        )
    send.assert_called_once()
    assert exited == {"1111"}
    assert st["pending_exit_skipped_symbols"] == []


def test_no_pending_sell_does_not_try_cancel():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker([{"symbol": "1111", "qty": 100}])
    with patch(_CANCEL, return_value=False) as cancel:
        _run(_inputs([_row("1111", -0.02)], {"1111"}), broker, st, send)
    cancel.assert_not_called()
    send.assert_called_once()


def test_small_change_counts_sell_min_change():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker([{"symbol": "1111", "qty": 100}])
    rows = [_row("1111", -0.02, diff_ratio=0.001)]
    _, _, exited = _run(_inputs(rows, {"1111"}), broker, st, send)
    send.assert_not_called()
    broker.get_positions.assert_not_called()
    assert st["skip_reasons"] == {"sell_min_change": 1}
    assert st["skipped_min_change"] == 1
    assert exited == set()


def test_positions_read_once_for_many_sells():
    st = stats_mod._new_stats()
    send = _sent()
    positions = [{"symbol": s, "qty": 100} for s in ("1111", "2222", "3333")]
    broker = _broker(positions)
    rows = [_row(s, -0.02) for s in ("1111", "2222", "3333")]
    _, _, exited = _run(_inputs(rows, {"1111", "2222", "3333"}), broker, st, send)
    broker.get_positions.assert_called_once()
    assert send.call_count == 3
    assert exited == {"1111", "2222", "3333"}


def test_without_position_records_nothing():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker([])
    _, _, exited = _run(_inputs([_row("1111", -0.02)], {"1111"}), broker, st, send)
    send.assert_not_called()
    assert st["zero_qty_exit_skipped_symbols"] == []  # 保有は読めたので [] で始まる
    assert exited == set()


def test_zero_sellable_qty_records_hold_qty():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker([{"symbol": "1111", "qty": 100, "hold_qty": 100}])
    _, _, exited = _run(_inputs([_row("1111", -0.02)], {"1111"}), broker, st, send)
    send.assert_not_called()
    assert st["zero_qty_exit_skipped_symbols"] == [
        {"symbol": "1111", "step": "sell", "qty": 100, "hold_qty": 100}
    ]
    assert st["skipped"] == 0
    assert exited == set()


def test_partial_hold_qty_sells_unlocked_shares():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker([{"symbol": "1111", "qty": 300, "hold_qty": 100}])
    _, _, exited = _run(_inputs([_row("1111", -0.02)], {"1111"}), broker, st, send)
    assert send.call_args.args[3] == 200
    assert exited == {"1111"}


def test_rejected_is_not_counted_nor_exited():
    st = stats_mod._new_stats()
    send = MagicMock(side_effect=[None, (OrderType.MARKET, 0.0, "成行")])
    broker = _broker([{"symbol": "1111", "qty": 100}, {"symbol": "2222", "qty": 100}])
    rows = [_row("1111", -0.02), _row("2222", -0.02)]
    _, _, exited = _run(_inputs(rows, {"1111", "2222"}), broker, st, send)
    assert send.call_count == 2
    assert st["sell_orders"] == 1
    assert [d["symbol"] for d in st["order_details"]] == ["2222"]
    assert st["total_turnover"] == 100000.0
    assert st["errors"] == 0
    assert exited == {"2222"}


def test_exception_counts_error_with_step_and_continues():
    st = stats_mod._new_stats()
    send = MagicMock(side_effect=[RuntimeError("boom"), (OrderType.MARKET, 0.0, "成行")])
    broker = _broker([{"symbol": "1111", "qty": 100}, {"symbol": "2222", "qty": 100}])
    rows = [_row("1111", -0.02), _row("2222", -0.02)]
    _, _, exited = _run(_inputs(rows, {"1111", "2222"}), broker, st, send)
    assert st["errors"] == 1
    assert st["order_exception_symbols"] == [{"symbol": "1111", "step": "sell"}]
    assert st["sell_orders"] == 1
    assert exited == {"2222"}


def test_get_positions_failure_keeps_zero_qty_none():
    st = stats_mod._new_stats()
    send = _sent()
    broker = MagicMock()
    broker.get_positions.side_effect = RuntimeError("down")
    _, _, exited = _run(_inputs([_row("1111", -0.02)], {"1111"}), broker, st, send)
    send.assert_not_called()
    assert st["errors"] == 1
    assert st["order_exception_symbols"] == [{"symbol": "1111", "step": "sell"}]
    assert st["zero_qty_exit_skipped_symbols"] is None
    assert exited == set()


def test_exited_keeps_existing_and_adds_only_sent():
    st = stats_mod._new_stats()
    send = _sent()
    broker = _broker(
        [{"symbol": "1111", "qty": 100}, {"symbol": "2222", "qty": 100, "hold_qty": 100}]
    )
    rows = [_row("1111", -0.02), _row("2222", -0.02), _row("3333", 0.0)]
    before = {"9999"}
    _, _, exited = _run(_inputs(rows, {"1111", "2222", "3333"}), broker, st, send, exited=before)
    assert exited is before
    assert exited == {"9999", "1111"}


def test_limit_sell_is_counted_but_not_exited():
    """指値の売りは届かず残りうるので exited に足さず、成行の売りだけを足す（#3862）。"""
    st = stats_mod._new_stats()
    send = MagicMock(
        side_effect=[(OrderType.LIMIT, 995.0, "low_volume"), (OrderType.MARKET, 0.0, "成行")]
    )
    broker = _broker([{"symbol": "1111", "qty": 100}, {"symbol": "2222", "qty": 100}])
    rows = [_row("1111", -0.02), _row("2222", -0.02)]
    _, _, exited = _run(_inputs(rows, {"1111", "2222"}), broker, st, send)
    assert exited == {"2222"}
    assert st["sell_orders"] == 2  # 注文の数え方は種類によらない
    assert [d["symbol"] for d in st["order_details"]] == ["1111", "2222"]
    assert st["total_turnover"] == 200000.0


@pytest.mark.parametrize(
    ("order_type", "price", "kept"),
    [(OrderType.LIMIT, 995.0, ["9001", "9002"]), (OrderType.MARKET, 0.0, ["9002"])],
)
def test_run_order_steps_counts_limit_sell_holding(order_type, price, kept):
    """指値の売りの保有は、相関ゲート・業種の枠・候補ごとの測り直しで数える（#3862）。"""
    positions = [
        {"symbol": s, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}
        for s in ("9001", "9002")
    ]
    broker = gate_helpers._make_broker(positions)
    predictions = pd.DataFrame(
        [gate_helpers._row(s, d) for s, d in (("9001", -0.03), ("9002", 0.0), ("8000", 0.03))]
    )

    def choose(**kw: Any) -> tuple[OrderType, float, str, str]:
        if kw["side"] == OrderSide.SELL:
            return order_type, price, "test", "open"
        return OrderType.MARKET, 0.0, "market", "open"

    gate = MagicMock(return_value=gate_helpers._CORR_OK)
    with (
        patch("src.trading.execution.runner.evaluate_correlation_gate", gate),
        patch(_SELECT, wraps=_select_buy_signals) as select,
    ):
        gate_helpers._run(
            broker,
            predictions,
            patch("src.trading.execution.runner._choose_order_params", side_effect=choose),
        )
    assert gate_helpers._sent(broker) == [("9001", OrderSide.SELL), ("8000", OrderSide.BUY)]
    assert gate.call_args_list[0].args[0] == kept  # 相関ゲート
    assert select.call_args.args[1] == kept  # 業種の枠の初めの数
    assert gate.call_args_list[1].args[0] == ["8000", *kept]  # 候補を足した測り直し
