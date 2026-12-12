"""月報の「発注の門」の節（#2753）。

日ごとの発注の記録（results/orders の 8:50 と results/orders/rule の 16:30）は月報に出ず、
相関の門やリスクの門が新規買いを何日止めたかを月の単位で読めなかった。date が対象の月に
入る記録を、道ごとに1行にまとめる。読むのは reporting/order_gate_trend.py の
load_order_gate_trend で、値は変えない。相関の門は、2つの道とも skip_reasons の correlation_gate が
1以上の日で数える（#3130）。欠け（null・鍵の無い記録）はどの数にも数えない。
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
# 相関の門は、新規の候補を実際に止めた日（skip_reasons の correlation_gate が1以上）で数える（#3130）。
# 8:50 の correlation_blocked は候補が無い朝・リスクの門で先に止めた朝も true になり、
# 16:30 の correlation_gate_allowed とそろわなかった。2つの道とも同じ列で数える
_CORRELATION_SKIP = "skip_correlation_gate"
_RULE_RISK = ("risk_gate_allowed", False)
# 8:50 のリスクの門は、ゲートが不合格だった朝（reason_code が文字）で数える（#3115）。
# 保有の上限の不合格は trading_stopped が False のままで、16:30 の risk_gate_allowed とそろわなかった。
# reason_code の鍵が無い前の記録は、今までどおり trading_stopped が True の朝も数える
_MORNING_REASON = "reason_code"
_MORNING_STOPPED = "trading_stopped"
_STALE = "stale_prediction_reason"


def _mask_where(df: pd.DataFrame, column: str, value: bool) -> pd.Series:
    """column が value の行の印（欠けは外す）。"""
    return df[column].fillna(not value).astype(bool) == value


def _days_where(df: pd.DataFrame, column: str, value: bool) -> int:
    """column が value の行の日数（欠けは数えない）。"""
    return int(df.loc[_mask_where(df, column, value), "date"].nunique())


def _risk_days(df: pd.DataFrame, route: str) -> int:
    """リスクの門で止めた日数。8:50 は reason_code が文字の朝、16:30 は allowed が False の日。"""
    if route != ROUTE_MORNING:
        return _days_where(df, *_RULE_RISK)
    reason = df[_MORNING_REASON].astype("string")
    mask = reason.notna() & (reason.str.len() > 0)
    mask = mask.fillna(False).astype(bool) | _mask_where(df, _MORNING_STOPPED, True)
    return int(df.loc[mask, "date"].nunique())


def _correlation_days(df: pd.DataFrame) -> int:
    """相関の門が新規の候補を止めた日数（skip_reasons が欠けた記録・列の無い月は数えない）。"""
    if _CORRELATION_SKIP not in df.columns:
        return 0
    mask = (df[_CORRELATION_SKIP] >= 1).fillna(False).astype(bool)
    return int(df.loc[mask, "date"].nunique())


def _route_line(df: pd.DataFrame, route: str) -> str:
    days = int(df["date"].nunique())
    buys = int(df["buy_orders"].sum(skipna=True))
    corr = _correlation_days(df)
    risk = _risk_days(df, route)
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
