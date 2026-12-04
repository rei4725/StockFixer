"""ユニットテスト: send_order の後の付帯の記録の失敗を、銘柄と step で残す（#2535）

_recorder が _record_order の失敗を受けたら、errors に1つ足すのは今までどおりで、
銘柄を order_exception_symbols に step つきで足す。期限を書けず取り消した新規は
record_cancelled、それ以外の記録の失敗は record_after_send にする。
呼び手の数え（buy_orders・order_details）は変えない。
"""

from unittest.mock import MagicMock, patch

import pandas as pd
from tests.unit.test_order_exception_symbols import _NOW, _read_record
from tests.unit.test_runner_rejected_orders import _broker, _row, _RunnerCase

from src.trading.execution import recording
from src.trading.execution.stats import _new_stats

_REAL_RECORDER = recording._recorder
_REAL_RECORD_ORDER = recording._record_order


def _failing_record(**kwargs):
    raise RuntimeError("diff down")


class TestRecorderExceptionSymbols(_RunnerCase):
    def _run_with_recorder(self, broker, predictions, record):
        def recorder(_record, stats):
            return _REAL_RECORDER(record, stats)

        with patch("src.trading.execution.runner._recorder", side_effect=recorder), patch(
            "src.trading.execution.gate_record.now_jst", return_value=_NOW
        ), self.assertLogs("src.trading.execution", level="ERROR"):
            stats = self._run(broker, predictions)
        return stats, _read_record()

    def test_record_failure_is_recorded_with_symbol_and_step(self):
        """新規買い 7000 の記録が落ちると record_after_send で残り、数えは変わらない"""
        broker = _broker()

        stats, record = self._run_with_recorder(
            broker, pd.DataFrame([_row("7000", 0.05)]), _failing_record
        )

        self.assertEqual(
            record["order_exception_symbols"],
            [{"symbol": "7000", "step": "record_after_send"}],
        )
        self.assertEqual(record["order_exception_count"], 1)
        self.assertEqual(record["errors"], 1)
        self.assertEqual(stats["buy_orders"], 1)
        self.assertEqual([d["symbol"] for d in stats["order_details"]], ["7000"])

    def test_cancelled_buy_is_recorded_as_cancelled(self):
        """紙の新規買いで期限を書けず取り消したら record_cancelled で残る"""
        broker = _broker()

        with patch(
            "src.trading.execution.recording._link_paper_order_metadata",
            side_effect=RuntimeError("link down"),
        ):
            stats, record = self._run_with_recorder(
                broker, pd.DataFrame([_row("7000", 0.05)]), _REAL_RECORD_ORDER
            )

        broker.cancel_order.assert_called_once_with("ord-2297")
        self.assertEqual(
            record["order_exception_symbols"],
            [{"symbol": "7000", "step": "record_cancelled"}],
        )
        self.assertEqual(record["errors"], 1)
        self.assertEqual(stats["buy_orders"], 1)


class TestRecorderDirect:
    def test_success_adds_no_exception_row(self):
        stats = _new_stats()
        record = MagicMock()

        _REAL_RECORDER(record, stats)(symbol="7203", order_result={"order_id": "x"})

        record.assert_called_once()
        assert stats["errors"] == 0
        assert stats["order_exception_symbols"] == []

    def test_sell_link_failure_is_not_cancelled_step(self):
        """決済の側は取り消さないので record_after_send のまま"""
        stats = _new_stats()
        broker = MagicMock()
        with patch(
            "src.trading.execution.recording._link_paper_order_metadata",
            side_effect=RuntimeError("link down"),
        ):
            _REAL_RECORDER(_REAL_RECORD_ORDER, stats)(
                market="jp",
                predicted_at="20261204_080000",
                symbol="7203",
                side=recording.OrderSide.SELL,
                qty=100,
                signal_price=1000.0,
                order_price=1000.0,
                order_type=recording.OrderType.MARKET,
                order_result={"order_id": "ord-1", "status": "pending"},
                broker=broker,
                mode="paper",
                trade_diff_sink=MagicMock(),
            )

        broker.cancel_order.assert_not_called()
        assert stats["errors"] == 1
        assert stats["order_exception_symbols"] == [{"symbol": "7203", "step": "record_after_send"}]
