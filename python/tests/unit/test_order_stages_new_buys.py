"""order_stages の run_new_buys を直に呼び、買えなかった候補の数え方と戻り値を確かめる（#3885）。"""

from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.trading.brokers.base import OrderSide, OrderType
from src.trading.execution import stats as stats_mod
from src.trading.execution.order_stages import OrderRunInputs, run_new_buys
from src.trading.types import CorrelationGateResult, TradingGateStatus

_SIZED = "src.trading.execution.order_stages._sized_entry_qty"
_SENT = (OrderType.MARKET, 0.0, "成行")


@pytest.fixture(autouse=True)
def _fixed_limits():
    """変動の小ささの線・1回の発注の上限・業種を、設定によらず決める（業種は銘柄ごとに別）。"""
    with (
        patch("src.trading.execution.entry_sizing.MIN_CHANGE_RATIO", 0.01),
        patch("src.trading.execution.selection.MAX_ORDERS_PER_RUN", 10),
        patch(
            "src.trading.execution.selection.get_symbol_sector",
            side_effect=lambda market, symbol: symbol,
        ),
    ):
        yield


def _row(symbol: str, score: float) -> dict[str, Any]:
    return {
        "market": "jp",
        "symbol": symbol,
        "multi_horizon_score": score,
        "effective_buy_threshold": 0.01,
        "effective_sell_threshold": -0.01,
        "diff_ratio": 0.05,
        "current_price": 1000.0,
        "confidence_ratio": 0.9,
    }


def _inputs(
    rows: list[dict[str, Any]],
    *,
    held: tuple[str, ...] = (),
    pending: tuple[str, ...] = (),
    corr_allowed: bool = True,
) -> OrderRunInputs:
    return OrderRunInputs(
        predictions=pd.DataFrame(rows),
        held_symbols=set(held),
        held_or_pending=set(held) | set(pending),
        gate_status=TradingGateStatus(is_allowed=True, stop_active=False),
        corr_gate=CorrelationGateResult(
            is_allowed=corr_allowed,
            enc=None,
            enc_threshold=0.0,
            avg_correlation=None,
            n_symbols=None,
        ),
        risk=MagicMock(),
        lot=100,
        risk_allowed=True,
        entry_error=None,
    )


class _Corr:
    """渡された一覧を残し、blocked の銘柄を含む一覧だけ False を返す corr_allows。"""

    def __init__(self, blocked: str | None = None) -> None:
        self.blocked = blocked
        self.calls: list[list[str]] = []

    def __call__(self, symbols: list[str]) -> bool:
        self.calls.append(list(symbols))
        return self.blocked not in symbols


def _sent_symbols(send: MagicMock) -> list[str]:
    assert all(c.args[2] == OrderSide.BUY for c in send.call_args_list)
    return [c.args[1] for c in send.call_args_list]


@pytest.mark.parametrize(
    ("first_qty", "first_send", "sent", "exceptions"),
    [
        pytest.param(100, None, ["A", "B"], [], id="rejected"),
        pytest.param(0, _SENT, ["B"], [], id="zero_qty"),
        pytest.param(
            100,
            RuntimeError("boom"),
            ["A", "B"],
            [{"symbol": "A", "step": "buy"}],
            id="exception",
        ),
    ],
)
def test_unbought_candidate_is_not_counted_for_next(first_qty, first_send, sent, exceptions):
    """A が買えなくても、上限まで残り1件の枠と B の相関の一覧に A を数えない。"""
    st = stats_mod._new_stats()
    results = {"A": first_send, "B": _SENT}

    def _send(row, symbol, *args):
        result = results[symbol]
        if isinstance(result, Exception):
            raise result
        return result

    def _qty(risk, row, symbol, *args):
        return first_qty if symbol == "A" else 100

    send = MagicMock(side_effect=_send)
    corr = _Corr()
    kept = ["H"]
    inp = _inputs([_row("A", 0.05), _row("B", 0.03)], held=("H",))
    with patch(_SIZED, side_effect=_qty):
        count = run_new_buys(inp, st, send, set(), "jp", 2, kept, corr)
    assert _sent_symbols(send) == sent
    assert corr.calls == [["A", "H"], ["B", "H"]]
    assert kept == ["H", "B"]
    assert count == 2
    assert st["buy_orders"] == 1
    assert [d["symbol"] for d in st["order_details"]] == ["B"]
    assert "max_positions" not in st["skip_reasons"]
    assert st["errors"] == len(exceptions)
    assert st["order_exception_symbols"] == exceptions


def test_bought_candidates_join_kept_and_first_is_not_measured():
    """kept が空の初めの候補は測らず、買えた候補は呼び手の kept と次の一覧に入る。"""
    st = stats_mod._new_stats()
    send = MagicMock(return_value=_SENT)
    corr = _Corr()
    kept: list[str] = []
    rows = [_row("A", 0.05), _row("B", 0.04), _row("C", 0.03)]
    with patch(_SIZED, return_value=100):
        run_new_buys(_inputs(rows), st, send, set(), "jp", 10, kept, corr)
    assert _sent_symbols(send) == ["A", "B", "C"]
    assert corr.calls == [["A", "B"], ["A", "B", "C"]]
    assert kept == ["A", "B", "C"]
    assert st["stopped_buy_symbols"] == []


def test_only_candidate_failing_corr_is_skipped():
    """B だけ線を割るとき、B を1件残して飛ばし、枠を使わず、C は B を数えずに測って買う。"""
    st = stats_mod._new_stats()
    send = MagicMock(return_value=_SENT)
    corr = _Corr(blocked="B")
    kept = ["H"]
    rows = [_row("A", 0.05), _row("B", 0.04), _row("C", 0.03)]
    with patch(_SIZED, return_value=100):
        count = run_new_buys(_inputs(rows, held=("H",)), st, send, set(), "jp", 3, kept, corr)
    assert _sent_symbols(send) == ["A", "C"]
    assert corr.calls == [["A", "H"], ["A", "B", "H"], ["A", "C", "H"]]
    assert kept == ["H", "A", "C"]
    assert count == 3
    assert st["skip_reasons"] == {"correlation_gate": 1}
    assert st["stopped_buy_symbols"] == [{"symbol": "B", "reason": "correlation_gate"}]


def test_closed_corr_gate_sends_nothing_and_records_all_candidates():
    """相関ゲートが不合格の回は送らず、候補だけを残し、保有・約定待ち・空売りの数を返す。"""
    st = stats_mod._new_stats()
    send = MagicMock(return_value=_SENT)
    corr = _Corr()
    kept = ["H"]
    # H・P・S は保有などで、D は買いの線に届かないので、候補は A と B だけ
    scores = {"H": 0.09, "P": 0.08, "S": 0.07, "A": 0.05, "B": 0.03, "D": 0.0}
    rows = [_row(symbol, score) for symbol, score in scores.items()]
    inp = _inputs(rows, held=("H",), pending=("P",), corr_allowed=False)
    with patch(_SIZED, return_value=100) as sized:
        count = run_new_buys(inp, st, send, {"S"}, "jp", 10, kept, corr)
    send.assert_not_called()
    sized.assert_not_called()
    assert corr.calls == []
    assert kept == ["H"]
    assert count == 3
    assert st["stopped_buy_symbols"] == [
        {"symbol": "A", "reason": "correlation_gate"},
        {"symbol": "B", "reason": "correlation_gate"},
    ]
    assert st["skip_reasons"] == {"correlation_gate": 2}
    assert st["zero_qty_symbols"] is None


def test_returned_count_adds_only_bought_to_held_pending_and_short():
    """戻り値は保有・約定待ち・空売りの3件に買えた2件だけを足した5件。上限で D は止まる。"""
    st = stats_mod._new_stats()
    send = MagicMock(side_effect=[_SENT, None, _SENT])  # B は断り
    rows = [_row("A", 0.05), _row("B", 0.04), _row("C", 0.03), _row("D", 0.02)]
    inp = _inputs(rows, held=("H",), pending=("P",))
    with patch(_SIZED, return_value=100):
        count = run_new_buys(inp, st, send, {"S"}, "jp", 5, ["H", "P"], _Corr())
    assert _sent_symbols(send) == ["A", "B", "C"]
    assert count == 5
    assert st["buy_orders"] == 2
    assert st["skip_reasons"] == {"max_positions": 1}
