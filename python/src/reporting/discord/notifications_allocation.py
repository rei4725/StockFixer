"""
Discord 配分戦略（紙。TQQQ と短期債）の知らせ

初期建玉作成・リバランスの回の建玉の変化を送る。予想のモデルと学習の知らせ
notifications_model.py から動かし、紙のレジームレバレッジの知らせ
notifications_regime_leverage.py と並べて置く（#3397）。
"""

from src.reporting.discord.discord_text import jst_time_field
from src.reporting.discord.webhook_sender import send_status_fields


def send_allocation_rebalance_report(
    action: str,
    tqqq_price: float,
    shy_price: float,
    tqqq_qty_before: float,
    shy_qty_before: float,
    cash_before: float,
    tqqq_qty_after: float,
    shy_qty_after: float,
    cash_after: float,
) -> bool:
    """配分戦略(TQQQ/短期債)の初期建玉作成・リバランス結果を Discord に通知する。

    Args:
        action: "initial"（初期建玉作成）、"rebalance"（リバランス）、
            "liquidate"（持ち高を手放して現金にした、#3880）
    """
    from src.reporting.discord.discord_notification_specs import ALLOCATION_REBALANCE_COMPLETION

    action_label = {"initial": "初期建玉作成", "liquidate": "手放し（現金化）"}.get(
        action, "リバランス"
    )
    fields = [
        jst_time_field(),
        {"name": "📌 種別", "value": action_label, "inline": True},
        {
            "name": "TQQQ",
            "value": f"{tqqq_qty_before:.4f}株 → {tqqq_qty_after:.4f}株 @ ${tqqq_price:,.2f}",
            "inline": False,
        },
        {
            "name": "SHY",
            "value": f"{shy_qty_before:.4f}株 → {shy_qty_after:.4f}株 @ ${shy_price:,.2f}",
            "inline": False,
        },
        {
            "name": "現金",
            "value": f"${cash_before:,.2f} → ${cash_after:,.2f}",
            "inline": False,
        },
    ]
    return send_status_fields(ALLOCATION_REBALANCE_COMPLETION, fields)
