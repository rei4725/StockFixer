"""ユニットテスト: 16:00 のルールの知らせに、判定できなかった銘柄を出す（#3138）

generate_rule_signals が判定できなかった銘柄（batch.unavailable）を知らせに渡し、
数と理由ごとの数、保有のうち判定できなかった銘柄の名前を1行で出す。
その日は「全銘柄 HOLD」と書かない。0件の日の文は今と同じにする。
"""

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.orchestration.jobs.rule_signal_notify import notify_rule_signals
from src.reporting.discord.notifications_rule import send_rule_daily_signals
from src.trading.brokers.base import BrokerBase
from src.trading.rule_execution import execute_rule_paper_trades


@dataclass(frozen=True)
class _Unavailable:
    symbol: str
    rule: str
    reason: str


_UNAVAILABLE = [
    _Unavailable("7203", "rsi", "データ不足"),
    _Unavailable("6758", "rsi", "データ不足"),
    _Unavailable("9984", "macd", "例外"),
]


def _sent_text(signals: list, **kwargs) -> str:
    with (
        patch(
            "src.reporting.discord.notifications_rule.send_webhook_text", return_value=True
        ) as sent,
        patch(
            "src.reporting.discord.notifications_rule.symbol_name_suffix",
            side_effect=lambda market, symbol: f" 名{symbol}",
        ),
        patch(
            "src.reporting.discord.notifications_rule.format_jst",
            return_value="2026/12/12 16:00 JST",
        ),
    ):
        send_rule_daily_signals(signals, "jp", 0, 0, 100, track_record={}, **kwargs)
    return str(sent.call_args.args[0])


class TestNoticeUnavailableLine:
    def test_line_shows_count_reasons_and_held_names(self):
        text = _sent_text(
            [],
            unavailable_reasons={"データ不足": 2, "例外": 1},
            unavailable_held=["7203"],
        )
        assert "判定できなかった: 3銘柄" in text
        assert "うち保有 1: `7203` 名7203" in text
        assert "データ不足=2 / 例外=1" in text
        assert "全銘柄 HOLD" not in text

    def test_held_unknown_omits_held_part(self):
        text = _sent_text([], unavailable_reasons={"例外": 1})
        assert "判定できなかった: 1銘柄" in text
        assert "うち保有" not in text
        assert "全銘柄 HOLD" not in text

    def test_text_unchanged_without_unavailable(self):
        base = _sent_text([])
        assert "本日はシグナルなし（全銘柄 HOLD）" in base
        assert _sent_text([], unavailable_reasons={}, unavailable_held=[]) == base
        assert _sent_text([], unavailable_reasons=None, unavailable_held=None) == base


class TestNotifyPassesUnavailable:
    def _notify(self, stats: dict, unavailable) -> MagicMock:
        with (
            patch("src.scoring.rule_report.load_rule_track_record", return_value={}),
            patch("src.reporting.discord.discord_utils.send_rule_daily_signals") as sent,
        ):
            notify_rule_signals([], "jp", stats, 100, unavailable)
        return sent

    def test_reason_counts_and_held_are_passed(self):
        stats = {"buy_orders": 0, "sell_orders": 0, "unavailable_held_symbols": ["7203"]}
        sent = self._notify(stats, _UNAVAILABLE)
        assert sent.call_args.kwargs["unavailable_reasons"] == {"データ不足": 2, "例外": 1}
        assert sent.call_args.kwargs["unavailable_held"] == ["7203"]

    def test_without_unavailable_passes_empty(self):
        sent = self._notify({"buy_orders": 0, "sell_orders": 0}, ())
        assert sent.call_args.kwargs["unavailable_reasons"] == {}
        assert sent.call_args.kwargs["unavailable_held"] is None

    def test_notice_failure_does_not_stop_the_job(self):
        with patch(
            "src.reporting.discord.discord_utils.send_rule_daily_signals",
            side_effect=RuntimeError("webhook"),
        ):
            notify_rule_signals([], "jp", {"buy_orders": 0, "sell_orders": 0}, 100, _UNAVAILABLE)


def test_execute_returns_held_unavailable_symbols():
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = [{"symbol": "7203"}, {"symbol": "8306"}]
    broker.get_short_positions = MagicMock(return_value=[])
    broker.get_pending_buy_symbols = MagicMock(return_value=set())
    risk = MagicMock()
    risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
    with (
        patch("src.trading.rule_execution.RiskManager", return_value=risk),
        patch("src.trading.rule_execution.save_rule_gate_record"),
    ):
        result = execute_rule_paper_trades(
            [{"symbol": "8306", "signal": 0, "price": 1500.0}],
            "jp",
            trade_diff_sink=InMemoryTradeDiffSink(),
            broker=broker,
            record_gate=True,
            unavailable_symbols=_UNAVAILABLE,
        )
    assert result["unavailable_held_symbols"] == ["7203"]
    broker.send_order.assert_not_called()
