"""月報の「発注の門」の節（#2753）。

日ごとの発注の記録（results/orders の 8:50 と results/orders/rule の 16:30）は月報に出ず、
相関の門やリスクの門が新規買いを何日止めたかを月の単位で読めなかった。date が対象の月に
入る記録を、道ごとに1行にまとめる。読むのは reporting/order_gate_trend.py の
load_order_gate_trend で、値は変えない。欠け（null・鍵の無い記録）はどの数にも数えない。
monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない。
"""

from __future__ import annotations

import pandas as pd

from src.reporting.order_gate_trend import ROUTE_MORNING, ROUTE_RULE, load_order_gate_trend

ORDER_GATE_SECTION = "## 発注の門"
_NO_DATA = "発注の記録データなし"
_HEADER = (
    "| 道 | 記録の日数 | 新規買いの数 | 相関の門で止めた日数 "
    "| リスクの門で止めた日数 | 予想が古かった日数 |"
)
# 道ごとの、門で止めた印の列と、止めたときの値（8:50 は True、16:30 は allowed が False）
_CORRELATION = {
    ROUTE_MORNING: ("correlation_blocked", True),
    ROUTE_RULE: ("correlation_gate_allowed", False),
}
_RISK = {
    ROUTE_MORNING: ("trading_stopped", True),
    ROUTE_RULE: ("risk_gate_allowed", False),
}
_STALE = "stale_prediction_reason"


def _days_where(df: pd.DataFrame, column: str, value: bool) -> int:
    """column が value の行の日数（欠けは数えない）。"""
    mask = df[column].fillna(not value).astype(bool) == value
    return int(df.loc[mask, "date"].nunique())


def _route_line(df: pd.DataFrame, route: str) -> str:
    corr_column, corr_value = _CORRELATION[route]
    risk_column, risk_value = _RISK[route]
    days = int(df["date"].nunique())
    buys = int(df["buy_orders"].sum(skipna=True))
    corr = _days_where(df, corr_column, corr_value)
    risk = _days_where(df, risk_column, risk_value)
    stale = _days_where(df, _STALE, True)
    return f"| {route} | {days} | {buys} | {corr} | {risk} | {stale} |"


def order_gate_lines(orders_dir: str, target_month: str) -> list[str]:
    """date が target_month（YYYY-MM）に入る発注の記録を、道ごとに1行で返す。"""
    lines = [ORDER_GATE_SECTION, ""]
    df = load_order_gate_trend(orders_dir)
    if not df.empty:
        df = df[df["date"].astype(str).str.startswith(f"{target_month}-")]
    if df.empty:
        return lines + [_NO_DATA, ""]
    rows = [
        _route_line(df[df["route"] == route], route)
        for route in (ROUTE_MORNING, ROUTE_RULE)
        if (df["route"] == route).any()
    ]
    return lines + [_HEADER, "|---|---|---|---|---|---|", *rows, ""]
