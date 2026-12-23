"""ユニットテスト: 16:30 の相関ゲートで、約定待ちの成行 SELL が全株に付いた保有を外す（#3836）

8:50 の道（#3831）と同じ pending_market_exits で、紙の口座のとき、拘束の無い全株に
約定待ちの成行 SELL が付いた保有を相関ゲートから外す。指値だけ・一部の株だけ・紙でない
口座・約定待ちを読めない晩は今までどおり数える。業種の枠と保有の上限は変えない。
"""

import unittest
from unittest.mock import MagicMock, patch

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide
from src.trading.execution.pending import PendingExits
from src.trading.rule_execution import execute_rule_paper_trades

_PRICE = 500.0
_UNSET = object()


def _long(symbol: str) -> dict:
    return {"symbol": symbol, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}


def _broker(positions: list[dict], *, name: str = "paper"):
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = name
    broker.get_positions.return_value = positions
    broker.get_short_positions = MagicMock(return_value=[])
    broker.send_order.side_effect = lambda symbol, side, qty, order_type: {
        "order_id": f"ord-{symbol}",
        "status": "pending",
    }
    return broker


def _corr(symbols, market, **_kwargs):
    # 保有が2銘柄以上で線を割る相関ゲート。新規買いの候補 1001 はどれとも相関が無い
    # （候補ごとの測り直し #3845 で候補を足しても、保有の数え方だけを見る）
    n_held = len([s for s in symbols if s != "1001"])
    return MagicMock(
        is_allowed=n_held < 2,
        reason=None if n_held < 2 else "ENC閾値未満",
        enc=None,
        avg_correlation=None,
        n_symbols=len(symbols),
        symbols=list(symbols),
    )


def _market_sell(qty: int) -> PendingExits:
    return PendingExits(sells=frozenset({"2000"}), market_sell_qty={"2000": qty})


class TestRuleCorrelationGateExcludesPendingMarketSells(unittest.TestCase):
    def _run(self, broker, pending=_UNSET):
        signals = [{"symbol": "1001", "signal": 1, "price": _PRICE}]
        risk = MagicMock()
        risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
        risk.calc_position_size.return_value = 100
        corr = MagicMock(side_effect=_corr)
        saved: list = []
        if pending is _UNSET:
            # 約定待ちを読めない晩: paper_orders の読み込みが落ちる
            load = patch(
                "src.trading.execution.pending.db_connection",
                side_effect=RuntimeError("db down"),
            )
        else:
            load = patch("src.trading.rule_execution._load_pending_exits", return_value=pending)
        with (
            load,
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch("src.trading.rule_execution.evaluate_correlation_gate", corr),
            patch("src.trading.rule_execution.get_symbol_sector", side_effect=lambda m, s: s),
            patch("src.trading.rule_execution.MAX_POSITIONS", 10),
            patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", 10),
            patch("src.trading.rule_execution.MAX_ORDERS_PER_RUN", 10),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
            patch("src.trading.execution.horizon_held._read_due_codes", return_value=set()),
            patch(
                "src.trading.rule_execution.save_rule_gate_record",
                side_effect=lambda record, **_: saved.append(record),
            ),
        ):
            result = execute_rule_paper_trades(
                signals,
                "jp",
                trade_diff_sink=InMemoryTradeDiffSink(),
                broker=broker,
                record_gate=True,
            )
        return result, saved[0], corr

    def _bought(self, broker) -> list[str]:
        return [
            c.kwargs["symbol"]
            for c in broker.send_order.call_args_list
            if c.kwargs["side"] == OrderSide.BUY
        ]

    def test_full_pending_market_sell_is_excluded_on_paper(self):
        broker = _broker([_long("2000"), _long("2001")])

        result, record, corr = self._run(broker, _market_sell(100))

        self.assertEqual(corr.call_args_list[0].args[0], ["2001"])
        self.assertEqual(self._bought(broker), ["1001.T"])
        self.assertEqual(record.correlation_excluded_pending_sells, ["2000"])
        self.assertEqual(record.correlation_symbols, ["2001"])
        self.assertEqual(result["buy_orders"], 1)

    def _assert_counted(self, broker, pending=_UNSET):
        result, record, corr = self._run(broker, pending)

        self.assertEqual(corr.call_args.args[0], ["2000", "2001"])
        self.assertEqual(self._bought(broker), [])
        self.assertEqual(result["skip_reasons"], {"correlation_gate": 1})
        self.assertEqual(record.correlation_excluded_pending_sells, [])

    def test_limit_only_pending_sell_is_counted(self):
        pending = PendingExits(
            sells=frozenset({"2000"}), limit_only_sells={"2000": ("ord-1",)}, market_sell_qty={}
        )
        self._assert_counted(_broker([_long("2000"), _long("2001")]), pending)

    def test_partial_pending_market_sell_is_counted(self):
        self._assert_counted(_broker([_long("2000"), _long("2001")]), _market_sell(50))

    def test_not_paper_broker_is_counted(self):
        broker = _broker([_long("2000"), _long("2001")], name="account")
        self._assert_counted(broker, _market_sell(100))

    def test_unreadable_pending_is_counted(self):
        self._assert_counted(_broker([_long("2000"), _long("2001")]))

    def test_field_is_none_when_gate_not_evaluated(self):
        broker = _broker([_long("2000"), _long("2001")])
        with patch("src.trading.rule_execution._apply_risk_gate", return_value=False):
            _result, record, corr = self._run(broker, _market_sell(100))

        corr.assert_not_called()
        self.assertIsNone(record.correlation_excluded_pending_sells)


if __name__ == "__main__":
    unittest.main()
