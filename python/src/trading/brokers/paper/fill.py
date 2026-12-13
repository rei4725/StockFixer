"""ペーパーの約定を保有と残高に書く（#1088 で paper_broker から移した）

呼び手は注文1件分をトランザクションで囲み、途中で落ちたら全部を戻す。
"""

from typing import Any

from src.domain.ports import TradeDiffSink
from src.domain.types import TradeDiffRecord
from src.trading.brokers.base import OrderSide
from src.trading.brokers.paper.short_registration import undo_short_registration
from src.utils.logger import get_logger

logger = get_logger(__name__)


def limit_fill_price(
    side: int, limit_price: float, open_price: float, high_price: float, low_price: float
) -> float | None:
    """指値が足に届いたときの約定の値段を返す。届かないときは None（#2204 で paper_broker から移した）

    買い・返済は安値が指値以下なら指値と始値の安い方、売り・空売りは高値が指値以上なら
    指値と始値の高い方で約定する。
    """
    if side == int(OrderSide.BUY) and low_price <= limit_price:
        return min(limit_price, open_price)
    if side == int(OrderSide.SELL) and high_price >= limit_price:
        return max(limit_price, open_price)
    if side == int(OrderSide.SHORT) and high_price >= limit_price:
        return max(limit_price, open_price)
    if side == int(OrderSide.SHORT_COVER) and low_price <= limit_price:
        return min(limit_price, open_price)
    return None


def record_trade_diff(
    sink: TradeDiffSink, diff_key: tuple[Any, Any, Any, Any, Any, Any], fill_price: float
) -> None:
    """約定の値段とシグナルの値段の差を記録する。予想に紐づかない注文は記録しない

    diff_key は注文の (market, symbol, predicted_at, side, signal_price, order_id)。
    約定は確定済みで戻らないので、記録の失敗は ERROR で受けて約定に数える（#1573）。
    """
    market, symbol, predicted_at, side, signal_price, order_id = diff_key
    if not (market and predicted_at and signal_price is not None):
        return
    diff = TradeDiffRecord(
        market=str(market),
        symbol=str(symbol),
        predicted_at=str(predicted_at),
        side=int(side),
        signal_price=float(signal_price),
        mode="paper",
        order_id=str(order_id),
        actual_price=fill_price,
    )
    try:
        sink.record(diff)
    except Exception:  # 約定は確定済みで戻らないので、約定に数える（#1573）
        logger.error(f"[paper] 約定の差分の記録に失敗: {order_id}", exc_info=True)


def claim_pending(con: Any, order_id: str, symbol: str) -> bool:
    """注文がまだ pending なら行を押さえて True を返す（#1419）

    約定の回が重なると、どちらも同じ注文を pending として読む。書き込みのトランザクションの
    始めに行を押さえて読み直し、先の回が約定・失効させた注文は False で飛ばす。
    Postgres は押さえを待った後に WHERE を読み直すので、先の回の確定後は行が返らない。
    """
    row = con.execute(
        "SELECT order_id FROM paper_orders WHERE order_id=%s AND status='pending' FOR UPDATE",
        [order_id],
    ).fetchone()
    if row is None:
        logger.warning("[paper] %s: 注文 %s は別の約定の回が処理済みのため飛ばす", symbol, order_id)
        return False
    return True


def expire_pending(
    con: Any, order_id: str, symbol: str, side: int, qty: int, limit_price: float
) -> bool:
    """引けた足でも届かなかった指値を失効させる。押さえられなければ何も書かず False（#3024）"""
    if not claim_pending(con, order_id, symbol):
        return False
    con.execute(
        "UPDATE paper_orders SET status='expired' WHERE order_id=%s",
        [order_id],
    )
    if side == int(OrderSide.SHORT):
        # cancel_order と同じく仮登録を戻す。行も分割で直してあるので、
        # 分割の直しの後の株数と指値で引く（#1219）
        undo_short_registration(con, symbol, qty, limit_price)
    return True


def reject_if_short_of_cash(
    con: Any, order_id: str, symbol: str, side: int, qty: int, fill_price: float
) -> str | None:
    """買いの代金が現金を超えれば rejected に書き、要と残の文を返す。買い以外と足りる買いは None（#3024）"""
    if side != int(OrderSide.BUY):
        return None
    cash = float(con.execute("SELECT balance FROM paper_balance LIMIT 1").fetchone()[0])
    if qty * fill_price > cash:
        # 発注は約定待ちを引かない残高で株数を決めるので、ここで検算する（#802）
        logger.warning(
            f"[paper] {symbol}: 現金不足（要 {qty * fill_price:.0f} / "
            f"残 {cash:.0f}）のため買いを約定させない（rejected）"
        )
        con.execute(
            "UPDATE paper_orders SET status='rejected' WHERE order_id=%s",
            [order_id],
        )
        return f"要 {qty * fill_price:.0f} / 残 {cash:.0f}"
    return None


def mark_filled(
    con: Any,
    order_id: str,
    qty: int,
    fill_price: float,
    filled_at: Any = None,
    settled_at: Any = None,
) -> None:
    """注文を filled に書く（#3205 で paper_broker から移した）

    filled_at と settled_at がどちらも None なら、どちらも CURRENT_TIMESTAMP で書く。
    据え置きの指値は、足の日の引けと書いた回の時刻を渡す（#2999、#3123）。
    """
    if filled_at is None and settled_at is None:
        con.execute(
            "UPDATE paper_orders SET status='filled', qty=%s, "
            "fill_price=%s, filled_at=CURRENT_TIMESTAMP, "
            "settled_at=CURRENT_TIMESTAMP WHERE order_id=%s",
            [qty, fill_price, order_id],
        )
        return
    con.execute(
        "UPDATE paper_orders SET status='filled', qty=%s, "
        "fill_price=%s, filled_at=%s, settled_at=%s WHERE order_id=%s",
        [qty, fill_price, filled_at, settled_at, order_id],
    )


def apply_fill(con: Any, order_id: str, symbol: str, side: int, qty: int, fill_price: float) -> int:
    """約定に合わせてポジションと残高を更新し、実際に約定した株数を返す

    SELL・SHORT_COVER で保有を超える分は保有分にクランプし、その株数を返す（#1184）。
    保有の無い SELL・SHORT_COVER は何も動かさず 0 を返す（#1190）。
    """
    existing = con.execute(
        "SELECT qty, avg_price FROM paper_positions WHERE symbol=%s", [symbol]
    ).fetchone()

    if side == int(OrderSide.BUY):
        cost = qty * fill_price
        # 残高を減少
        con.execute("UPDATE paper_balance SET balance = balance - %s", [cost])
        if existing:
            old_qty, old_avg = existing
            new_qty = old_qty + qty
            new_avg = (old_avg * old_qty + fill_price * qty) / new_qty
            con.execute(
                "UPDATE paper_positions SET qty=%s, avg_price=%s, "
                "updated_at=CURRENT_TIMESTAMP WHERE symbol=%s",
                [new_qty, new_avg, symbol],
            )
        else:
            con.execute(
                "INSERT INTO paper_positions "
                "(symbol, qty, avg_price, updated_at) VALUES (%s, %s, %s, CURRENT_TIMESTAMP)",
                [symbol, qty, fill_price],
            )
    elif side == int(OrderSide.SELL):
        # 未保有銘柄の SELL は現金を計上せず、約定した株数を 0 で返す（幻の現金水増しを防止）。
        # 保有数量を超える SELL は保有分にクランプする（過大な現金計上を防止）。
        if not existing:
            logger.warning(
                "[paper] %s: 未保有のため SELL をスキップ（現金・実現損益を計上しない）", symbol
            )
            return 0
        old_qty, old_avg = existing
        sell_qty = min(qty, old_qty)
        if sell_qty < qty:
            logger.warning(
                "[paper] %s: 売却数量 %d が保有 %d を超過 → 保有分にクランプ",
                symbol,
                qty,
                old_qty,
            )
        proceeds = sell_qty * fill_price
        con.execute("UPDATE paper_balance SET balance = balance + %s", [proceeds])
        new_qty = old_qty - sell_qty
        if new_qty <= 0:
            con.execute("DELETE FROM paper_positions WHERE symbol=%s", [symbol])
        else:
            con.execute(
                "UPDATE paper_positions SET qty=%s, "
                "updated_at=CURRENT_TIMESTAMP WHERE symbol=%s",
                [new_qty, symbol],
            )
        realized_pnl = (fill_price - old_avg) * sell_qty
        con.execute(
            "UPDATE paper_orders SET realized_pnl=%s WHERE order_id=%s",
            [realized_pnl, order_id],
        )
        return sell_qty
    elif side == int(OrderSide.SHORT):
        # 空売り新規: send_order で仮登録済みの avg_short_price を実際の約定値段で直す
        existing_short = con.execute(
            "SELECT qty, avg_short_price FROM paper_short_positions WHERE symbol=%s",
            [symbol],
        ).fetchone()
        if existing_short:
            old_qty, old_avg = existing_short
            # 仮登録の平均は、前の保有と今回の注文の price（成行は 0.0）を混ぜている。
            # その price の分を約定の値段に置き換え、前の保有と約定の加重平均にする（#1115）
            # 権利落ちの日は保有と qty が分割で直っているが、注文の行はまだ分割前なので、
            # 仮登録の分は注文の行の price と株数の積（分割で変わらない金額）で引く
            order = con.execute(
                "SELECT price, qty FROM paper_orders WHERE order_id=%s", [order_id]
            ).fetchone()
            if order and order[0] is not None and order[1] is not None:
                provisional_amount = float(order[0]) * int(order[1])
            else:
                provisional_amount = fill_price * qty
            new_avg = old_avg + (fill_price * qty - provisional_amount) / old_qty
            con.execute(
                "UPDATE paper_short_positions SET avg_short_price=%s, "
                "updated_at=CURRENT_TIMESTAMP WHERE symbol=%s",
                [new_avg, symbol],
            )
        else:
            con.execute(
                "INSERT INTO paper_short_positions "
                "(symbol, qty, avg_short_price, opened_at, updated_at) "
                "VALUES (%s, %s, %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)",
                [symbol, qty, fill_price],
            )
    elif side == int(OrderSide.SHORT_COVER):
        # 空売り返済: paper_short_positions から qty を減算し実現損益を記録
        # 保有を超える返済は SELL と同じく保有分にクランプする（#1161）
        existing_short = con.execute(
            "SELECT qty, avg_short_price FROM paper_short_positions WHERE symbol=%s",
            [symbol],
        ).fetchone()
        if not existing_short:
            logger.warning(
                "[paper] %s: 空売りの保有が無いため SHORT_COVER をスキップ（実現損益を計上しない）",
                symbol,
            )
            return 0
        old_qty, old_avg = existing_short
        cover_qty = min(qty, old_qty)
        if cover_qty < qty:
            logger.warning(
                "[paper] %s: 返済数量 %d が空売りの保有 %d を超過 → 保有分にクランプ",
                symbol,
                qty,
                old_qty,
            )
        new_qty = old_qty - cover_qty
        if new_qty <= 0:
            con.execute("DELETE FROM paper_short_positions WHERE symbol=%s", [symbol])
        else:
            con.execute(
                "UPDATE paper_short_positions SET qty=%s, "
                "updated_at=CURRENT_TIMESTAMP WHERE symbol=%s",
                [new_qty, symbol],
            )
        realized_pnl = (old_avg - fill_price) * cover_qty
        # 建てるときは残高を動かさないので、返済のときに損益だけを残高へ移す（#1147）
        con.execute("UPDATE paper_balance SET balance = balance + %s", [realized_pnl])
        con.execute(
            "UPDATE paper_orders SET realized_pnl=%s WHERE order_id=%s",
            [realized_pnl, order_id],
        )
        return cover_qty
    return qty
