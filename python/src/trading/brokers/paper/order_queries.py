"""紙の注文の照会（#2480）

PaperBroker の照会のうち、接続を受けて paper_orders を読むだけの部品。
接続を開くのと「今日」を取るのは paper_broker.py に残す（テストがそこで差し替える）。
"""

from datetime import date
from typing import Any, Callable, Optional

from src.trading.brokers.base import OrderSide


def read_pending_buy_symbols(con: Any) -> set[str]:
    """約定待ちの BUY がある銘柄コードを返す（get_positions は約定前の買いを含まない、#1137）"""
    rows = con.execute(
        "SELECT DISTINCT symbol FROM paper_orders WHERE status='pending' AND side=%s",
        [int(OrderSide.BUY)],
    ).fetchall()
    return {str(sym).replace(".T", "") for (sym,) in rows}


def read_pending_buy_order_id(con: Any, sym: str) -> Optional[Any]:
    """銘柄の約定待ちの BUY の order_id を1つ返す。無ければ None（#802、#3205 で paper_broker から移した）"""
    waiting = con.execute(
        "SELECT order_id FROM paper_orders "
        "WHERE symbol=%s AND side=%s AND status='pending' LIMIT 1",
        [sym, int(OrderSide.BUY)],
    ).fetchone()
    return waiting[0] if waiting else None


def read_rule_buy_symbols_placed(
    con: Any, today: date, after_close: Callable[[Any, date], bool]
) -> set[str]:
    """predicted_at の無い約定待ちの BUY のうち、today の引けの後に出た銘柄コードを返す（#1660）

    after_close は created_at と today を受ける絞り込み（paper_broker の差し替えが効くよう受け取る）。
    """
    rows = con.execute(
        "SELECT symbol, created_at FROM paper_orders "
        "WHERE status='pending' AND side=%s AND predicted_at IS NULL",
        [int(OrderSide.BUY)],
    ).fetchall()
    return {
        str(sym).replace(".T", "") for (sym, created_at) in rows if after_close(created_at, today)
    }


def read_realized_pnl(con: Any) -> tuple[float, int, Optional[str]]:
    """約定した決済の (通算の実現損益, 件数, 最初の約定日時) を返す"""
    row = con.execute(
        "SELECT SUM(realized_pnl), COUNT(*), MIN(filled_at) "
        "FROM paper_orders WHERE status='filled' AND side IN (%s, %s) "
        "AND realized_pnl IS NOT NULL",
        [int(OrderSide.SELL), int(OrderSide.SHORT_COVER)],
    ).fetchone()
    # SUM/COUNT クエリは必ず 1 行を返すが fetchone() の型は Optional なので明示ガード
    if row is None:
        return 0.0, 0, None
    return float(row[0] or 0.0), int(row[1] or 0), str(row[2]) if row[2] else None


def read_today_orders(con: Any) -> list[dict[str, Any]]:
    """当日の注文一覧を返す"""
    # 文の字下げも paper_broker.py にあった時のまま残す
    rows = con.execute("""
                SELECT order_id, symbol, side, qty, price, status
                FROM paper_orders
                WHERE DATE(created_at) = CURRENT_DATE
                ORDER BY created_at DESC
                """).fetchall()
    return [
        {
            "order_id": oid,
            "symbol": sym,
            "side": side,
            "qty": qty,
            "price": prc,
            "status": st,
        }
        for oid, sym, side, qty, prc, st in rows
    ]
