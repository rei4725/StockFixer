"""紙の売買を往復（買いから売り）で組み、入った道別・月別にまとめて表示する（#1817）

読むだけ。paper_orders に書き込まない。
"""

import sys
from typing import Optional

from src.reporting.paper_roundtrips import (
    RoundTripGroup,
    build_roundtrips,
    count_phantom_sells,
    load_paper_roundtrip_orders,
    summarize_roundtrips,
)
from src.trading.paper_equity import _default_split_loader
from src.trading.paper_equity_loaders import recording_split_loader
from src.utils.db import get_readonly_connection
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _rate(value: Optional[float]) -> str:
    return "-" if value is None else f"{value * 100:+.2f}%"


def _pf_tail(g: RoundTripGroup) -> str:
    """行の末尾に足すプロフィットファクターと勝ち・負けの平均の騰落率（None は -）"""
    pf = "-" if g.profit_factor is None else f"{g.profit_factor:.2f}"
    return f"  PF {pf}  勝ち平均 {_rate(g.avg_win_return)}  負け平均 {_rate(g.avg_loss_return)}"


def main() -> None:
    con = get_readonly_connection()
    try:
        orders = load_paper_roundtrip_orders(con)
    finally:
        con.close()
    # 分割の記録が取れない銘柄は止めずに生の株数で数え、末尾に書く（#2714）
    unadjusted: list[str] = []
    trips, open_lots, unmatched = build_roundtrips(
        orders, split_loader=recording_split_loader(_default_split_loader, unadjusted)
    )
    summary = summarize_roundtrips(trips)

    print("\n=== 紙の往復 道別 ===")
    for g in summary.by_route:
        print(
            f"  {g.route:<10} 往復 {g.trips:>4}  勝ち {g.wins:>4}  勝率 {g.win_rate * 100:5.1f}%"
            f"  損益 {g.pnl:>14,.0f}  平均保有 {g.avg_holding_days:5.1f}日{_pf_tail(g)}"
        )
    print("\n=== 紙の往復 道と月 ===")
    for g in summary.by_month:
        print(
            f"  {g.route:<10} {g.key}  往復 {g.trips:>4}  勝ち {g.wins:>4}  損益 {g.pnl:>14,.0f}"
            f"{_pf_tail(g)}"
        )
    print("\n=== 紙の往復 道別 出た道 ===")
    for g in summary.by_route:
        print(
            f"  {g.route:<10} 同じ道で出た 往復 {g.same_exit_trips:>4}  損益 {g.same_exit_pnl:>14,.0f}"
            f"  違う道で出た 往復 {g.cross_exit_trips:>4}  損益 {g.cross_exit_pnl:>14,.0f}"
        )
    print(f"\n  往復の損益の合計: {summary.total_pnl:,.0f}")
    print(f"  開いたままの買い: {len(open_lots)} 件 {sum(lot.qty for lot in open_lots)} 株")
    print(f"  株数を動かさなかった売り（realized_pnl なし）: {count_phantom_sells(orders)} 件")
    print(
        f"  買いの残りを超えた売り: {sum(unmatched.values())} 株 {dict(sorted(unmatched.items()))}"
    )
    print(f"  分割の記録が取れず直さなかった銘柄: {len(unadjusted)} 件 {sorted(unadjusted)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"紙の往復の報告に失敗しました: {e}", exc_info=True)
        sys.exit(1)
