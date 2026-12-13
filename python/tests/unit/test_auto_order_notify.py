"""自動発注の後の知らせ（auto_order_notify）の直のテスト（#2096）。"""

from unittest.mock import patch

from config.settings import CORRELATION_ENC_THRESHOLD
from src.orchestration.jobs.auto_order_notify import (
    auto_order_failure_message,
    notify_auto_order_completion,
    notify_correlation_blocked,
    order_failure_count,
)
from src.reporting.discord.discord_utils import send_daily_order_completion
from src.trading.execution.stats import SL_TP_PARAMS_DEFAULT_STEP, _new_stats

_COMPLETION = "src.reporting.discord.discord_utils.send_daily_order_completion"
_CORRELATION = "src.reporting.discord.discord_utils.send_correlation_alert"
_TRADE_LINES = "src.orchestration.jobs.trade_lines.order_trade_lines"
_NO_PREDICTION_FIELD = "⚠️ 予想が無く売りを判定しなかった保有"


class TestNotifyAutoOrderCompletion:
    def test_passes_stats_and_defaults(self):
        stats = {"buy_orders": 2, "sell_orders": 1}
        with (
            patch(_COMPLETION) as send,
            patch(_TRADE_LINES, return_value=["line"]) as lines,
        ):
            notify_auto_order_completion(stats, "paper")
        lines.assert_called_once_with(stats)
        send.assert_called_once_with(
            buy_orders=2,
            sell_orders=1,
            mode="paper",
            trading_stopped=False,
            stop_reason=None,
            daily_loss=None,
            daily_loss_limit=None,
            errors=0,
            sl_tp_unevaluable_symbols=None,
            skipped=0,
            skip_reasons=None,
            details=["line"],
            params_default_holdings=0,
            params_gate_stopped=False,
            held_without_prediction_symbols=None,
        )

    def test_passes_given_values(self):
        stats = {
            "buy_orders": 0,
            "sell_orders": 3,
            "trading_stopped": True,
            "stop_reason": "loss",
            "daily_loss": -100.0,
            "daily_loss_limit": 200.0,
            "errors": 4,
            "sl_tp_unevaluable_symbols": ["7203"],
            "skipped": 230,
            "skip_reasons": {"sector_cap": 208, "max_orders_per_run": 22},
        }
        with patch(_COMPLETION) as send, patch(_TRADE_LINES, return_value=[]):
            notify_auto_order_completion(stats, "paper")
        kwargs = send.call_args.kwargs
        assert kwargs["skipped"] == 230
        assert kwargs["skip_reasons"] == {"sector_cap": 208, "max_orders_per_run": 22}
        assert kwargs["trading_stopped"] is True
        assert kwargs["stop_reason"] == "loss"
        assert kwargs["daily_loss"] == -100.0
        assert kwargs["daily_loss_limit"] == 200.0
        assert kwargs["errors"] == 4
        assert kwargs["sl_tp_unevaluable_symbols"] == ["7203"]

    def test_unscanned_sl_tp_none_shows_no_field(self):
        """SL/TP を走査しなかった朝の None でも落ちず、評価できずの欄を出さない（#2846）"""
        stats = _new_stats()
        assert stats["sl_tp_unevaluable_symbols"] is None
        with (
            patch("src.reporting.discord.discord_utils.send_status_fields") as sf,
            patch(_TRADE_LINES, return_value=[]),
        ):
            notify_auto_order_completion(stats, "paper")
        names = [f["name"] for f in sf.call_args.args[1]]
        assert "⚠️ SL/TP 評価できず" not in names

    def test_held_without_prediction_shows_count_and_symbols(self):
        """予想が無く売りを判定しなかった保有の数と銘柄を欄に出す（#3174）"""
        stats = _new_stats()
        stats["held_without_prediction_symbols"] = ["7203", "6758"]
        with (
            patch("src.reporting.discord.discord_utils.send_status_fields") as sf,
            patch(_TRADE_LINES, return_value=[]),
        ):
            notify_auto_order_completion(stats, "paper")
        by_name = {f["name"]: f["value"] for f in sf.call_args.args[1]}
        value = by_name[_NO_PREDICTION_FIELD]
        assert value.startswith("2 件: ")
        assert "7203" in value
        assert "6758" in value

    def test_held_without_prediction_none_or_empty_shows_no_field(self):
        """None と空の一覧では欄を出さず、今の知らせと同じ欄になる（#3174）"""
        baseline = {"buy_orders": 0, "sell_orders": 0}
        with (
            patch("src.reporting.discord.discord_utils.send_status_fields") as sf,
            patch(_TRADE_LINES, return_value=[]),
        ):
            notify_auto_order_completion(baseline, "paper")
            base_names = [f["name"] for f in sf.call_args.args[1]]
            for value in (None, []):
                stats = {**baseline, "held_without_prediction_symbols": value}
                notify_auto_order_completion(stats, "paper")
                names = [f["name"] for f in sf.call_args.args[1]]
                assert _NO_PREDICTION_FIELD not in names
                assert names == base_names

    def test_send_failure_does_not_raise(self):
        stats = {"buy_orders": 1, "sell_orders": 0}
        with (
            patch(_COMPLETION, side_effect=RuntimeError("boom")),
            patch(_TRADE_LINES, return_value=[]),
        ):
            notify_auto_order_completion(stats, "paper")

    def test_missing_key_does_not_raise(self):
        with patch(_COMPLETION) as send:
            notify_auto_order_completion({}, "paper")
        send.assert_not_called()


def _default_line_stats(n_default: int, errors_extra: int = 0) -> dict:
    """params の門の1件と既定の線の保有 n_default 件（と注文の失敗 errors_extra 件）の stats。"""
    rows = [{"symbol": f"{7000 + i}", "step": SL_TP_PARAMS_DEFAULT_STEP} for i in range(n_default)]
    rows += [{"symbol": f"{8000 + i}", "step": "sell"} for i in range(errors_extra)]
    return {
        "buy_orders": 0,
        "sell_orders": 0,
        "errors": 1 + n_default + errors_extra,
        "params_unreadable_reason": "optimal_params.json が無い",
        "order_exception_symbols": rows,
    }


class TestOrderErrorCountExcludesGate:
    """完了の知らせの「注文エラー」から params の門と既定の線を引く（#2570）。"""

    def test_gate_and_default_line_only_gives_zero_errors(self):
        stats = _default_line_stats(n_default=3)
        with patch(_COMPLETION) as send, patch(_TRADE_LINES, return_value=[]):
            notify_auto_order_completion(stats, "paper")
        kwargs = send.call_args.kwargs
        assert kwargs["errors"] == 0
        assert kwargs["params_default_holdings"] == 3
        assert kwargs["params_gate_stopped"] is True

    def test_gate_fields_shown_separately_in_discord(self):
        with patch("src.reporting.discord.discord_utils.send_status_fields") as sf:
            send_daily_order_completion(
                buy_orders=0,
                sell_orders=0,
                errors=0,
                params_default_holdings=3,
                params_gate_stopped=True,
            )
        fields = sf.call_args.args[1]
        by_name = {f["name"]: f["value"] for f in fields}
        assert by_name["⚠️ 注文エラー"] == "0 件"
        gate = by_name["⚠️ optimal_params.json が読めない"]
        assert "既定の損切りの線で判定した保有 3 件" in gate
        assert "新規を止めた" in gate

    def test_no_gate_field_on_normal_day(self):
        with patch("src.reporting.discord.discord_utils.send_status_fields") as sf:
            send_daily_order_completion(buy_orders=1, sell_orders=0, errors=2)
        names = [f["name"] for f in sf.call_args.args[1]]
        assert "⚠️ optimal_params.json が読めない" not in names

    def test_order_exceptions_only_keep_count(self):
        stats = {
            "buy_orders": 1,
            "sell_orders": 0,
            "errors": 2,
            "order_exception_symbols": [
                {"symbol": "7203", "step": "sell"},
                {"symbol": "6758", "step": "buy"},
            ],
        }
        with patch(_COMPLETION) as send, patch(_TRADE_LINES, return_value=[]):
            notify_auto_order_completion(stats, "paper")
        kwargs = send.call_args.kwargs
        assert kwargs["errors"] == 2
        assert kwargs["params_default_holdings"] == 0
        assert kwargs["params_gate_stopped"] is False
        assert auto_order_failure_message(stats) == "自動発注で注文の失敗が 2 件あった"

    def test_notice_count_matches_failure_message(self):
        stats = _default_line_stats(n_default=2, errors_extra=1)
        with patch(_COMPLETION) as send, patch(_TRADE_LINES, return_value=[]):
            notify_auto_order_completion(stats, "paper")
        assert send.call_args.kwargs["errors"] == order_failure_count(stats) == 1
        message = auto_order_failure_message(stats)
        assert message.startswith("自動発注で注文の失敗が 1 件")
        assert "既定の損切りの線で判定した保有 2 件" in message
        assert "optimal_params.json が読めず新規を止めた" in message


class TestNotifyCorrelationBlocked:
    def test_not_blocked_sends_nothing(self):
        with patch(_CORRELATION) as send:
            notify_correlation_blocked({"correlation_blocked": False})
            notify_correlation_blocked({})
        send.assert_not_called()

    def test_blocked_uses_defaults(self):
        with patch(_CORRELATION) as send:
            notify_correlation_blocked({"correlation_blocked": True})
        send.assert_called_once_with(
            enc=0.0,
            enc_threshold=CORRELATION_ENC_THRESHOLD,
            avg_correlation=0.0,
            n_symbols=0,
            symbols=[],
        )

    def test_blocked_passes_values(self):
        stats = {
            "correlation_blocked": True,
            "enc": 1.5,
            "avg_correlation": 0.8,
            "n_held_symbols": 2,
            "held_symbols_list": ["7203", "6758"],
        }
        with patch(_CORRELATION) as send:
            notify_correlation_blocked(stats)
        send.assert_called_once_with(
            enc=1.5,
            enc_threshold=CORRELATION_ENC_THRESHOLD,
            avg_correlation=0.8,
            n_symbols=2,
            symbols=["7203", "6758"],
        )

    def test_send_failure_does_not_raise(self):
        with patch(_CORRELATION, side_effect=RuntimeError("boom")):
            notify_correlation_blocked({"correlation_blocked": True})
