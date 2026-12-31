"""ユニットテスト: 16:30 のルールの道の相関ゲートで、手放す保有を外して測る（#3817）

同じ回に全株を売る保有（#2752）と、翌朝のホライズン決済で手放す保有（#3491）を、
8:50 の道（#3816）と同じ exclude_exiting で外す。線の値・窓の日数は変えない。
"""

import unittest
from unittest.mock import MagicMock, patch

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.execution import horizon_held
from src.trading.rule_execution import execute_rule_paper_trades

_PRICE = 500.0


def _long(symbol: str) -> dict:
    return {"symbol": symbol, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}


def _broker(positions: list[dict], *, name: str = "mock", rejected: set[str] = frozenset()):
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = name
    broker.get_positions.return_value = positions
    broker.get_short_positions = MagicMock(return_value=[])

    def _send(symbol, side, qty, order_type):
        if symbol in rejected:
            return {"order_id": "", "status": "rejected"}
        return {"order_id": f"ord-{symbol}", "status": "pending"}

    broker.send_order.side_effect = _send
    return broker


_CANDIDATES = {"1001", "4519"}


def _corr(symbols, market, **_kwargs):
    # 保有が2銘柄以上で線を割る相関ゲート。新規買いの候補はどれとも相関が無い
    # （候補ごとの測り直し #3845 で候補を足しても、保有の数え方だけを見る）
    n_held = len([s for s in symbols if s not in _CANDIDATES])
    return MagicMock(
        is_allowed=n_held < 2,
        reason=None if n_held < 2 else "ENC閾値未満",
        enc=None,
        avg_correlation=None,
        n_symbols=len(symbols),
        symbols=list(symbols),
    )


class TestRuleCorrelationGateExcludesExits(unittest.TestCase):
    def _run(self, broker, signals, *, due=frozenset(), sector=None, gate=_corr, max_sector=10):
        risk = MagicMock()
        risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
        risk.calc_position_size.return_value = 100
        corr = MagicMock(side_effect=gate)
        saved: list = []
        with (
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch("src.trading.rule_execution.evaluate_correlation_gate", corr),
            patch(
                "src.trading.rule_execution.get_symbol_sector",
                side_effect=sector or (lambda market, s: s),
            ),
            patch("src.trading.rule_execution.MAX_POSITIONS", 10),
            patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", max_sector),
            patch("src.trading.rule_execution.MAX_ORDERS_PER_RUN", 10),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
            patch(
                "src.trading.execution.horizon_held._read_due_codes",
                return_value=set(due),
            ),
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
        return result, saved, corr

    def _bought(self, broker) -> list[str]:
        return [
            c.kwargs["symbol"]
            for c in broker.send_order.call_args_list
            if c.kwargs["side"] == OrderSide.BUY
        ]

    def test_sold_holding_is_excluded_from_correlation_gate(self):
        # #2752: 保有2銘柄のうち1銘柄に売りのシグナル → 残りの1銘柄で測り、新規買いを止めない
        broker = _broker([_long("2000"), _long("2001")])
        signals = [
            {"symbol": "1001", "signal": 1, "price": _PRICE},
            {"symbol": "2000", "signal": -1, "price": _PRICE},
        ]

        result, saved, corr = self._run(broker, signals)

        self.assertEqual(corr.call_args_list[0].args[0], ["2001"])
        self.assertEqual(self._bought(broker), ["1001.T"])
        self.assertEqual(result["sell_orders"], 1)
        self.assertEqual(saved[0].correlation_gate_allowed, True)
        self.assertEqual(saved[0].correlation_symbols, ["2001"])
        self.assertEqual(saved[0].correlation_n_symbols, 1)
        self.assertEqual(saved[0].correlation_excluded_sells, ["2000"])

    def test_rejected_sell_is_still_counted(self):
        # #2752: 断られた売りの銘柄は今までどおり相関ゲートに数える
        broker = _broker([_long("2000"), _long("2001")], rejected={"2000.T"})
        signals = [
            {"symbol": "1001", "signal": 1, "price": _PRICE},
            {"symbol": "2000", "signal": -1, "price": _PRICE},
        ]

        result, saved, corr = self._run(broker, signals)

        self.assertEqual(corr.call_args.args[0], ["2000", "2001"])
        self.assertEqual(self._bought(broker), [])
        self.assertEqual(result["skip_reasons"], {"correlation_gate": 1})
        self.assertEqual(saved[0].correlation_excluded_sells, [])

    def test_buy_step_error_still_sells_then_reraises(self):
        # #2752: 新規買いの判定の手順が落ちた回は、売りを出してから投げ直す
        error = RuntimeError("sector lookup down")
        broker = _broker([_long("2000"), _long("3000")])
        signals = [
            {"symbol": "1001", "signal": 1, "price": _PRICE},
            {"symbol": "2000", "signal": -1, "price": _PRICE},
        ]

        def _fail(market, s):
            raise error

        with self.assertRaises(RuntimeError) as caught:
            # 2000 を売った後は 3000 の1銘柄で相関ゲートを通り、業種の枠で落ちる
            self._run(broker, signals, sector=_fail)

        self.assertIs(caught.exception, error)
        broker.send_order.assert_called_once_with(
            symbol="2000.T", side=OrderSide.SELL, qty=100, order_type=OrderType.MARKET
        )

    def test_horizon_exits_are_excluded_on_paper(self):
        # #3491: 保有3銘柄のうち2銘柄の期限が今日 → 残りの1銘柄で測り、新規買いを止めない
        broker = _broker([_long("285A"), _long("5801"), _long("6753")], name="paper")
        signals = [{"symbol": "4519", "signal": 1, "price": _PRICE}]

        _result, saved, corr = self._run(broker, signals, due={"285A", "5801"})

        self.assertEqual(corr.call_args_list[0].args[0], ["6753"])
        self.assertEqual(self._bought(broker), ["4519.T"])
        self.assertEqual(saved[0].correlation_symbols, ["6753"])
        self.assertEqual(saved[0].correlation_excluded_horizon_exits, ["285A", "5801"])

    def test_holdings_not_due_are_still_counted(self):
        # #3491: 期限が明日以後・期限の無い保有は今までどおり数える（読み出しが返さない）
        broker = _broker([_long("285A"), _long("5801"), _long("6753")], name="paper")
        signals = [{"symbol": "4519", "signal": 1, "price": _PRICE}]

        result, saved, corr = self._run(broker, signals, due=set())

        self.assertEqual(corr.call_args.args[0], ["285A", "5801", "6753"])
        self.assertEqual(self._bought(broker), [])
        self.assertEqual(result["skip_reasons"], {"correlation_gate": 1})
        self.assertEqual(saved[0].correlation_excluded_horizon_exits, [])

    def test_horizon_exits_are_not_read_off_paper(self):
        # 紙でない口座の保有は paper_orders の期限で外さない
        broker = _broker([_long("285A"), _long("5801"), _long("6753")], name="account")
        signals = [{"symbol": "4519", "signal": 1, "price": _PRICE}]

        _result, _saved, corr = self._run(broker, signals, due={"285A", "5801"})

        self.assertEqual(corr.call_args.args[0], ["285A", "5801", "6753"])

    def test_pending_buy_with_past_due_is_counted_in_correlation_gate(self):
        # #3938: 約定待ちの BUY だけの銘柄は、前の保有の期限が切れていても翌朝の決済で売られない
        broker = _broker([_long("6753")], name="paper")
        broker.get_pending_buy_symbols = MagicMock(return_value={"5801"})
        signals = [{"symbol": "4519", "signal": 1, "price": _PRICE}]

        result, saved, corr = self._run(broker, signals, due={"5801"})

        self.assertEqual(corr.call_args_list[0].args[0], ["5801", "6753"])
        self.assertEqual(saved[0].correlation_excluded_horizon_exits, [])
        self.assertEqual(self._bought(broker), [])
        self.assertEqual(result["skip_reasons"], {"correlation_gate": 1})

    def test_pending_buy_with_past_due_is_counted_in_sector_cap(self):
        # #3938: 同じ銘柄を業種の枠の初めの数にも入れ、同じ業種の候補だけを止める
        broker = _broker([_long("6753")], name="paper")
        broker.get_pending_buy_symbols = MagicMock(return_value={"5801"})
        signals = [
            {"symbol": "4519", "signal": 1, "price": _PRICE},
            {"symbol": "1001", "signal": 1, "price": _PRICE},
        ]
        sectors = {"5801": "同じ業種", "4519": "同じ業種"}

        result, _saved, _corr_mock = self._run(
            broker,
            signals,
            due={"5801"},
            sector=lambda market, s: sectors.get(s, s),
            gate=lambda symbols, market, **_: MagicMock(is_allowed=True, reason=None),
            max_sector=1,
        )

        self.assertEqual(self._bought(broker), ["1001.T"])
        self.assertEqual(result["skip_reasons"], {"sector_cap": 1})

    def test_due_holding_with_pending_buy_is_still_excluded(self):
        # #3938: 約定済みの保有が期限なら、同じ銘柄に約定待ちの BUY があっても今までどおり外す
        broker = _broker([_long("5801"), _long("6753")], name="paper")
        broker.get_pending_buy_symbols = MagicMock(return_value={"5801"})
        signals = [{"symbol": "4519", "signal": 1, "price": _PRICE}]

        _result, saved, corr = self._run(broker, signals, due={"5801"})

        self.assertEqual(corr.call_args_list[0].args[0], ["6753"])
        self.assertEqual(saved[0].correlation_excluded_horizon_exits, ["5801"])


class TestDueHorizonExitCodes(unittest.TestCase):
    def test_reads_due_through_today_for_paper(self):
        broker = MagicMock(broker_name="paper")
        with (
            patch.object(horizon_held, "_read_due_codes", return_value={"285A"}) as read,
            patch.object(horizon_held, "today_jst_iso", return_value="2026-12-16"),
        ):
            self.assertEqual(horizon_held.due_horizon_exit_codes(broker), {"285A"})
        read.assert_called_once_with("2026-12-16")

    def test_sql_matches_horizon_exit_but_includes_today(self):
        sql = horizon_held._DUE_SQL
        self.assertIn("DISTINCT ON (symbol)", sql)
        self.assertIn("status = 'filled'", sql)
        self.assertIn("target_exit_date IS NOT NULL", sql)
        self.assertIn("CAST(target_exit_date AS VARCHAR) <= %s", sql)

    def test_read_strips_suffix(self):
        con = MagicMock()
        con.execute.return_value.fetchall.return_value = [("285A.T",), ("5801",)]
        ctx = MagicMock()
        ctx.__enter__.return_value = con
        with patch.object(horizon_held, "db_connection", return_value=ctx):
            codes = horizon_held._read_due_codes("2026-12-16")
        self.assertEqual(codes, {"285A", "5801"})
        self.assertEqual(con.execute.call_args.args[1], [int(OrderSide.BUY), "2026-12-16"])


if __name__ == "__main__":
    unittest.main()
