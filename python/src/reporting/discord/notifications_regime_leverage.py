"""
Discord レジームレバレッジ戦略（紙）の知らせ

建てた・決済した（転換・損切り・追証）回だけを送る。判定と記録は
trading/regime_leverage_strategy が持ち、ここは値を受け取って並べるだけである（#3078）。
BC どうしは import しないため、判定の型ではなく値を引数で受け取る。
"""

import logging
from typing import Optional

from src.reporting.discord.discord_notification_specs import (
    REGIME_LEVERAGE_ENTRY,
    REGIME_LEVERAGE_EXIT,
)
from src.reporting.discord.discord_text import jst_time_field
from src.reporting.discord.webhook_sender import send_status_fields

logger = logging.getLogger(__name__)

_REASON_LABELS = {
    "regime_entry": "上げの流れで建てた",
    "regime_flip": "流れの転換で決済",
    "initial_stop": "損切りで決済",
    "margin_call": "追証で決済",
}


def send_regime_leverage_report(
    *,
    action: str,
    reason: str,
    shares: float,
    spy_price_usd: float,
    usdjpy_rate: float,
    equity_now_jpy: float,
    equity_at_entry_jpy: Optional[float] = None,
    stop_price_jpy: Optional[float] = None,
    maintenance_ratio: Optional[float] = None,
) -> bool:
    """レジームレバレッジ戦略の建てた・決済した回を Discord に知らせる。

    Args:
        action: "entry"（建てた）または "exit"（決済した）
        reason: regime_entry・regime_flip・initial_stop・margin_call
    """
    spec = REGIME_LEVERAGE_ENTRY if action == "entry" else REGIME_LEVERAGE_EXIT
    fields = [
        jst_time_field(),
        {"name": "📌 理由", "value": _REASON_LABELS.get(reason, reason), "inline": True},
        {"name": "株数", "value": f"{shares:,.4f}株", "inline": True},
        {"name": "SPY", "value": f"${spy_price_usd:,.2f}", "inline": True},
        {"name": "ドル円", "value": f"{usdjpy_rate:,.2f}", "inline": True},
        {"name": "評価額", "value": f"¥{equity_now_jpy:,.0f}", "inline": True},
    ]
    if equity_at_entry_jpy is not None and equity_at_entry_jpy > 0:
        change = equity_now_jpy / equity_at_entry_jpy - 1.0
        fields.append(
            {
                "name": "建てたときの評価額",
                "value": f"¥{equity_at_entry_jpy:,.0f}（{change:+.2%}）",
                "inline": False,
            }
        )
    if stop_price_jpy is not None:
        fields.append({"name": "損切りの線", "value": f"¥{stop_price_jpy:,.0f}", "inline": True})
    if maintenance_ratio is not None:
        fields.append({"name": "維持率", "value": f"{maintenance_ratio:.1%}", "inline": True})
    return send_status_fields(spec, fields)
