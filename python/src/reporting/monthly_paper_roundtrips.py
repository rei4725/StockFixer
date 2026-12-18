"""月報の「紙の往復（道別）」の節（#3012）。

入った道（8:50 の予想の道・16:30 のルールの道）ごとの紙の往復の成績は、手で流す
run_paper_roundtrips.py にしか出なかった。月報に、出た月が対象の月の往復を市場と入った道
ごとに1行ずつ並べる。往復は reporting/paper_roundtrips.py の build_roundtrips で組み、
値は変えない。往復は損益を通貨で持つので、jp（円）と us（ドル）は混ぜずに市場ごとに組む。

reporting は trading を import できないので、約定した注文の読み手と分割の読み手の作り手は
合成ルート（orchestration/jobs/periodic.py）から受け取る。読み手が無い回は「データなし」、
読みが落ちた回は logger.error を出して「読めなかった」の1行にし、月報の保存は止めない。
monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない。
"""

from __future__ import annotations

from typing import Callable, Optional

import pandas as pd

from src.reporting.paper_roundtrips import (
    RoundTripGroup,
    SplitLoader,
    build_roundtrips,
    summarize_roundtrips,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

PAPER_ROUNDTRIPS_SECTION = "## 紙の往復（道別）"
_NO_DATA = "紙の往復データなし"
_FAILED = "紙の往復を読めなかった"
_NO_TRIPS = "対象の月に出た紙の往復なし"
_HEADER = (
    "| 市場 | 入った道 | 往復 | 勝ち | 勝率 | 損益 | PF | 勝ち平均 | 負け平均 "
    "| 同じ道で出た | 違う道で出た |"
)
_SEPARATOR = "|---|---|---|---|---|---|---|---|---|---|---|"

OrdersLoader = Callable[[], pd.DataFrame]
SplitLoaderFactory = Callable[[list[str]], Optional[SplitLoader]]


def _rate(value: Optional[float]) -> str:
    return "-" if value is None else f"{value * 100:+.2f}%"


def _pnl(market: str, value: float) -> str:
    """jp は円で整数、ほかはドルで小数2桁。"""
    return f"{value:,.0f}" if market == "jp" else f"{value:,.2f}"


def _row(market: str, g: RoundTripGroup) -> str:
    pf = "-" if g.profit_factor is None else f"{g.profit_factor:.2f}"
    return (
        f"| {market} | {g.route} | {g.trips} | {g.wins} | {g.win_rate * 100:.1f}% "
        f"| {_pnl(market, g.pnl)} | {pf} | {_rate(g.avg_win_return)} "
        f"| {_rate(g.avg_loss_return)} | {g.same_exit_trips} | {g.cross_exit_trips} |"
    )


def _rows(
    orders: pd.DataFrame,
    target_month: str,
    split_loader: Optional[SplitLoader],
    unadjusted: list[str],
) -> tuple[list[str], int]:
    """市場ごとに往復を組み、出た月が target_month の往復を入った道ごとの行にする。

    分割の記録が取れず unadjusted に入った銘柄の往復は、生の株数と値段で当てた幻の損益を
    持ちうるので、道別の行の数字から外す（#3600）。外した往復の数も返す。
    """
    rows: list[str] = []
    dropped = 0
    if orders.empty or "market" not in orders.columns:
        return rows, dropped
    for market, group in orders.groupby(orders["market"].astype(str), sort=True):
        start = len(unadjusted)
        trips, _, _ = build_roundtrips(group, split_loader=split_loader)
        skipped = set(unadjusted[start:])
        in_month = [t for t in trips if t.exit_month == target_month]
        kept = [t for t in in_month if t.symbol not in skipped]
        dropped += len(in_month) - len(kept)
        rows += [_row(str(market), g) for g in summarize_roundtrips(kept).by_route]
    return rows, dropped


def _unadjusted_line(unadjusted: list[str], dropped: int) -> str:
    """末尾の行。取れない銘柄が無い回は今までと同じ行にする。"""
    names = sorted(set(unadjusted))
    line = f"分割の記録が取れず直さなかった銘柄: {len(names)} 件"
    if not names:
        return line
    return f"{line}（{', '.join(names)}）。道別の数字から外した往復: {dropped} 件"


def paper_roundtrip_lines(
    target_month: str,
    orders_loader: Optional[OrdersLoader],
    split_loader_factory: Optional[SplitLoaderFactory],
) -> list[str]:
    """紙の往復を市場と入った道ごとに数え、節の行を返す。

    orders_loader は約定した買いと売りの DataFrame を返す読み手（load_paper_roundtrip_orders
    の形）。split_loader_factory は分割を直せなかった銘柄を入れるリストを受け取り、分割の
    読み手を返す。
    """
    lines = [PAPER_ROUNDTRIPS_SECTION, ""]
    if orders_loader is None:
        return lines + [_NO_DATA, ""]
    unadjusted: list[str] = []
    try:
        split_loader = split_loader_factory(unadjusted) if split_loader_factory else None
        rows, dropped = _rows(orders_loader(), target_month, split_loader, unadjusted)
    except Exception as e:
        logger.error("月報の紙の往復の読み込み失敗: %s", e, exc_info=True)
        return lines + [_FAILED, ""]
    body = [_HEADER, _SEPARATOR, *rows] if rows else [_NO_TRIPS]
    return lines + body + ["", _unadjusted_line(unadjusted, dropped), ""]
