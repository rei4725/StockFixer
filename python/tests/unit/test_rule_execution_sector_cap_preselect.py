"""ユニットテスト: 16:30 のルールの道で、業種の枠は株数を決める前の候補で数える（#2721）

売買のルールの実験 S-001（#1610・PR 1750）は、業種の枠を株数を決めた後に発注した銘柄だけで
数えていた。4週の判定で紙の売買の超過の騰落率が下がったため、マージ前の数え方に戻した。
業種の上限は、相関ゲートを通った後の新規買いの候補を、保有と約定待ちの業種から数え始めて
シグナルの順にふるう。株数0で飛ばす候補も枠を使う。
"""

import unittest
from unittest.mock import MagicMock, patch

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.rule_execution import execute_rule_paper_trades

# 1銘柄の上限 100_000 円・単元 100 株では、1000 円を超える銘柄は株数0になる
_CHEAP = 500.0
_EXPENSIVE = 2000.0


def _long(symbol: str) -> dict:
    return {"symbol": symbol, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}


def _broker(positions: list[dict], pending_buys: object = None) -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = positions
    broker.get_short_positions = MagicMock(return_value=[])
    broker.send_order.return_value = {"order_id": "ord-2721", "status": "pending"}
    if isinstance(pending_buys, Exception):
        broker.get_pending_buy_symbols = MagicMock(side_effect=pending_buys)
    elif pending_buys is not None:
        broker.get_pending_buy_symbols = MagicMock(return_value=pending_buys)
    return broker


class TestRuleSectorCapCountsCandidatesBeforeSizing(unittest.TestCase):
    def _run(self, broker: MagicMock, signals: list[dict], *, sector=None, record_gate=False):
        risk = MagicMock()
        risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
        risk.calc_position_size.return_value = 1000
        corr = MagicMock(return_value=MagicMock(is_allowed=True, reason=None))
        saved: list = []
        with (
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch("src.trading.rule_execution.evaluate_correlation_gate", corr),
            patch(
                "src.trading.rule_execution.get_symbol_sector",
                side_effect=sector or (lambda market, s: "A"),
            ),
            patch("src.trading.rule_execution.MAX_POSITIONS", 10),
            patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", 2),
            patch("src.trading.rule_execution.MAX_ORDERS_PER_RUN", 10),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
            patch(
                "src.trading.rule_execution.save_rule_gate_record",
                side_effect=lambda record, **_: saved.append(record),
            ),
        ):
            result = execute_rule_paper_trades(
                signals,
                "jp",
                initial_budget_per_trade=100_000,
                trade_diff_sink=InMemoryTradeDiffSink(),
                broker=broker,
                record_gate=record_gate,
            )
        return result, saved

    def test_zero_qty_candidates_use_sector_slots(self):
        broker = _broker([])
        signals = [
            {"symbol": "1001", "signal": 1, "price": _EXPENSIVE},
            {"symbol": "1002", "signal": 1, "price": _EXPENSIVE},
            {"symbol": "1003", "signal": 1, "price": _CHEAP},
        ]

        result, saved = self._run(broker, signals, record_gate=True)

        broker.send_order.assert_not_called()
        self.assertEqual(result["buy_orders"], 0)
        self.assertEqual(result["skipped"], 3)
        self.assertEqual(saved[0].skip_reasons, {"zero_qty_budget_cap": 2, "sector_cap": 1})

    def test_sector_cap_is_checked_before_position_sizing(self):
        broker = _broker([])
        signals = [{"symbol": s, "signal": 1, "price": _CHEAP} for s in ("1001", "1002", "1003")]
        risk_calls: list[str] = []

        def _sector(market, s):
            return "A"

        with patch(
            "src.trading.rule_execution.RiskManager",
        ) as risk_cls:
            risk = risk_cls.return_value
            risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
            risk.calc_position_size.side_effect = lambda symbol, price: (
                risk_calls.append(symbol) or 1000
            )
            with (
                patch(
                    "src.trading.rule_execution.evaluate_correlation_gate",
                    MagicMock(return_value=MagicMock(is_allowed=True, reason=None)),
                ),
                patch("src.trading.rule_execution.get_symbol_sector", side_effect=_sector),
                patch("src.trading.rule_execution.MAX_POSITIONS", 10),
                patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", 2),
                patch("src.trading.rule_execution.MAX_ORDERS_PER_RUN", 10),
                patch(
                    "src.trading.rule_execution.get_ticker",
                    side_effect=lambda market, symbol: f"{symbol}.T",
                ),
            ):
                result = execute_rule_paper_trades(
                    signals, "jp", trade_diff_sink=InMemoryTradeDiffSink(), broker=broker
                )

        # 業種の上限で落ちた3つ目は株数を計算しない
        self.assertEqual(risk_calls, ["1001", "1002"])
        self.assertEqual(result["skip_reasons"], {"sector_cap": 1})

    def test_three_buyable_candidates_only_first_two_and_third_is_sector_cap(self):
        broker = _broker([])
        signals = [{"symbol": s, "signal": 1, "price": _CHEAP} for s in ("1001", "1002", "1003")]

        result, saved = self._run(broker, signals, record_gate=True)

        bought = [c.kwargs["symbol"] for c in broker.send_order.call_args_list]
        self.assertEqual(bought, ["1001.T", "1002.T"])
        self.assertEqual(result["buy_orders"], 2)
        self.assertEqual(saved[0].skip_reasons, {"sector_cap": 1})

    def test_sector_filled_by_held_and_pending_blocks_buy(self):
        broker = _broker([_long("2000")], pending_buys={"2001.T"})
        signals = [
            {"symbol": "1001", "signal": 1, "price": _CHEAP},
            {"symbol": "3001", "signal": 1, "price": _CHEAP},
        ]
        sectors = {"2000": "A", "2001": "A", "1001": "A", "3001": "B"}

        result, saved = self._run(
            broker, signals, sector=lambda market, s: sectors[s], record_gate=True
        )

        bought = [c.kwargs["symbol"] for c in broker.send_order.call_args_list]
        self.assertEqual(bought, ["3001.T"])
        self.assertEqual(saved[0].skip_reasons, {"sector_cap": 1})

    def test_sector_lookup_error_stops_buys_places_sell_and_reraises(self):
        error = RuntimeError("sector lookup down")
        broker = _broker([_long("2000")])
        signals = [
            {"symbol": "1001", "signal": 1, "price": _CHEAP},
            {"symbol": "2000", "signal": -1, "price": _CHEAP},
        ]

        def _fail(market, s):
            raise error

        with self.assertRaises(RuntimeError) as caught:
            self._run(broker, signals, sector=_fail)

        self.assertIs(caught.exception, error)
        broker.send_order.assert_called_once_with(
            symbol="2000.T", side=OrderSide.SELL, qty=100, order_type=OrderType.MARKET
        )


if __name__ == "__main__":
    unittest.main()
