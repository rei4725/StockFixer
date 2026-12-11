"""regime_leverage_log テーブルの読み書き。"""

from datetime import datetime, timezone
from typing import Optional

from src.trading.regime_leverage_strategy.types import (
    RegimeLeverageDecision,
    RegimeLeverageSnapshot,
)
from src.utils.db._connection import _db_connection
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_latest_snapshot() -> Optional[RegimeLeverageSnapshot]:
    """最新の状態行を返す。まだ1行も無ければ None。"""
    with _db_connection() as con:
        row = con.execute("""
            SELECT id, executed_at, action, reason, spy_price_usd, usdjpy_rate, shares,
                   entry_date, entry_price_jpy, entry_commission_jpy, equity_at_entry_jpy,
                   stop_price_jpy, equity_now_jpy, maintenance_ratio
            FROM regime_leverage_log
            ORDER BY id DESC
            LIMIT 1
            """).fetchone()
    if row is None:
        return None
    return RegimeLeverageSnapshot(
        id=row[0],
        executed_at=row[1],
        action=row[2],
        reason=row[3],
        spy_price_usd=row[4],
        usdjpy_rate=row[5],
        shares=row[6],
        entry_date=row[7],
        entry_price_jpy=row[8],
        entry_commission_jpy=row[9],
        equity_at_entry_jpy=row[10],
        stop_price_jpy=row[11],
        equity_now_jpy=row[12],
        maintenance_ratio=row[13],
    )


def get_last_daily_check_at() -> Optional[datetime]:
    """今の建玉で損切り・マージンコールを最後に判定した時刻を返す(#933)。

    日次の回の行(daily_noop)か建てた行(regime_entry)のうち一番新しい行の時刻。建てた行は
    引けで約定するので、その時刻までに引けた足は判定しなくてよい。まだ1行も無ければ None。
    """
    with _db_connection() as con:
        row = con.execute("""
            SELECT executed_at
            FROM regime_leverage_log
            WHERE reason IN ('daily_noop', 'regime_entry')
            ORDER BY id DESC
            LIMIT 1
            """).fetchone()
    if row is None:
        return None
    executed_at: datetime = row[0]
    return executed_at


def load_regime_leverage_log(
    since: Optional[datetime] = None,
) -> list[RegimeLeverageSnapshot]:
    """regime_leverage_log の行を id の順に返す（読むだけ。#2094）。

    since を渡すと executed_at がそれ以後の行だけを返す。
    """
    sql = """
        SELECT id, executed_at, action, reason, spy_price_usd, usdjpy_rate, shares,
               entry_date, entry_price_jpy, entry_commission_jpy, equity_at_entry_jpy,
               stop_price_jpy, equity_now_jpy, maintenance_ratio
        FROM regime_leverage_log
        """
    params: list[object] = []
    if since is not None:
        sql += " WHERE executed_at >= %s"
        params.append(since)
    sql += " ORDER BY id"
    with _db_connection() as con:
        rows = con.execute(sql, params).fetchall()
    return [
        RegimeLeverageSnapshot(
            id=r[0],
            executed_at=r[1],
            action=r[2],
            reason=r[3],
            spy_price_usd=r[4],
            usdjpy_rate=r[5],
            shares=r[6],
            entry_date=r[7],
            entry_price_jpy=r[8],
            entry_commission_jpy=r[9],
            equity_at_entry_jpy=r[10],
            stop_price_jpy=r[11],
            equity_now_jpy=r[12],
            maintenance_ratio=r[13],
        )
        for r in rows
    ]


def insert_snapshot(
    decision: RegimeLeverageDecision, executed_at: Optional[datetime] = None
) -> None:
    """新しい状態行を追記する。

    行の時刻は executed_at、無ければ decision.executed_at で書く。どちらも None なら
    今までどおり DB の既定(CURRENT_TIMESTAMP)にする。時刻はタイムゾーンの無い UTC に
    そろえて書く(DB の executed_at はタイムゾーンの無い UTC。#942・#3017)。
    """
    params: list[object] = [
        decision.action,
        decision.reason,
        decision.spy_price_usd,
        decision.usdjpy_rate,
        decision.shares,
        decision.entry_date,
        decision.entry_price_jpy,
        decision.entry_commission_jpy,
        decision.equity_at_entry_jpy,
        decision.stop_price_jpy,
        decision.equity_now_jpy,
        decision.maintenance_ratio,
    ]
    columns = """
                action, reason, spy_price_usd, usdjpy_rate, shares,
                entry_date, entry_price_jpy, entry_commission_jpy, equity_at_entry_jpy,
                stop_price_jpy, equity_now_jpy, maintenance_ratio"""
    row_at = executed_at if executed_at is not None else decision.executed_at
    if row_at is not None:
        if row_at.tzinfo is not None:
            row_at = row_at.astimezone(timezone.utc).replace(tzinfo=None)
        columns += ", executed_at"
        params.append(row_at)
    placeholders = ", ".join(["%s"] * len(params))
    with _db_connection() as con:
        con.execute(
            f"""
            INSERT INTO regime_leverage_log ({columns}
            ) VALUES ({placeholders})
            """,  # nosec B608 - 列の名前は固定の文字列だけ。値は全部パラメータで渡す
            params,
        )
    logger.info(
        "regime_leverage_log 追記: action=%s reason=%s shares=%.4f equity_now_jpy=%.2f",
        decision.action,
        decision.reason,
        decision.shares,
        decision.equity_now_jpy,
    )
