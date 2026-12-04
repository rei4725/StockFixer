"""自動発注の後の知らせ（完了の知らせと相関リスクの警告）と、ジョブの失敗の文。

run_daily_auto_order から行数の上限を離すために移した（#2096）。
注文の失敗の数は order_failure_count の1か所で数え、完了の知らせとジョブの失敗の文で
同じ数を出す（#2570）。
"""

from collections.abc import Mapping
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)


def _params_gate(stats: Mapping[str, Any]) -> int:
    """optimal_params.json が読めず新規を止めた日は1（#2191）。"""
    return 1 if stats.get("params_unreadable_reason") else 0


def _params_default_holdings(stats: Mapping[str, Any]) -> int:
    """SL/TP を既定の損切りの線で判定した保有の数（#2548）。"""
    from src.trading.execution.stats import count_params_default_holdings

    return count_params_default_holdings(stats)


def order_failure_count(stats: Mapping[str, Any]) -> int:
    """errors から params の門の1件と既定の線の保有を引いた、注文の失敗の数（#2570）。"""
    errors = int(stats.get("errors", 0))
    return errors - _params_gate(stats) - _params_default_holdings(stats)


def auto_order_failure_message(stats: Mapping[str, Any]) -> str:
    """自動発注のジョブの失敗の文。注文の失敗でない errors は分けて書く。

    params の門の1件（#2191）と、SL/TP を既定の損切りの線で判定した保有（#2548）は、
    注文の失敗の数から引いて別に書く。daily.py から移した（#2570）。
    """
    params_gate = _params_gate(stats)
    default_line = _params_default_holdings(stats)
    if not params_gate and not default_line:
        return f"自動発注で注文の失敗が {stats['errors']} 件あった"
    parts = [f"自動発注で注文の失敗が {order_failure_count(stats)} 件"]
    if default_line:
        parts.append(f"SL/TP を既定の損切りの線で判定した保有 {default_line} 件")
    if params_gate:
        parts.append("optimal_params.json が読めず新規を止めた")
    return "、".join(parts)


def notify_auto_order_completion(stats, mode) -> None:
    """自動発注の完了を Discord に知らせる。送れなくてもログに残すだけで投げない。"""
    try:
        from src.orchestration.jobs.trade_lines import order_trade_lines
        from src.reporting.discord.discord_utils import send_daily_order_completion

        send_daily_order_completion(
            buy_orders=stats["buy_orders"],
            sell_orders=stats["sell_orders"],
            mode=mode,
            trading_stopped=stats.get("trading_stopped", False),
            stop_reason=stats.get("stop_reason"),
            daily_loss=stats.get("daily_loss"),
            daily_loss_limit=stats.get("daily_loss_limit"),
            errors=order_failure_count(stats),
            sl_tp_unevaluable_symbols=stats.get("sl_tp_unevaluable_symbols"),
            skipped=stats.get("skipped", 0),
            skip_reasons=stats.get("skip_reasons"),
            details=order_trade_lines(stats),
            params_default_holdings=_params_default_holdings(stats),
            params_gate_stopped=bool(_params_gate(stats)),
        )
    except Exception as e:
        logger.error("自動発注完了通知失敗: %s", e, exc_info=True)


def notify_correlation_blocked(stats) -> None:
    """相関リスクで止めた日だけ警告を送る。送れなくてもログに残すだけで投げない。"""
    if stats.get("correlation_blocked"):
        try:
            from config.settings import CORRELATION_ENC_THRESHOLD
            from src.reporting.discord.discord_utils import send_correlation_alert

            send_correlation_alert(
                enc=stats.get("enc", 0.0),
                enc_threshold=CORRELATION_ENC_THRESHOLD,
                avg_correlation=stats.get("avg_correlation", 0.0),
                n_symbols=stats.get("n_held_symbols", 0),
                symbols=stats.get("held_symbols_list", []),
            )
        except Exception as e:
            logger.error("相関リスク警告通知失敗: %s", e, exc_info=True)
