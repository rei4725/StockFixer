"""
翌朝のホライズン決済で手放す紙の保有を読む（#3817・#3491）

選び方は orchestration/jobs/horizon_exit.py の期限切れの選び方にそろえ、比べだけを
「今日より前」から「今日以前」にする。16:30 の回から見ると、今日を期限とする保有は
翌朝の決済で売られるため。読むのは紙の注文の表なので、紙の口座の保有だけに使う。
"""

from typing import Any

from src.trading.brokers.base import OrderSide
from src.utils.db import db_connection
from src.utils.japan_time import now_jst

# 銘柄ごとに今の保有を作った最後の filled の BUY の期限だけを見る（horizon_exit.py と同じ）
_DUE_SQL = """
    SELECT symbol
    FROM (
        SELECT DISTINCT ON (symbol) symbol, target_exit_date
        FROM paper_orders
        WHERE side = %s
          AND status = 'filled'
        ORDER BY symbol, filled_at DESC NULLS LAST, created_at DESC, order_id DESC
    ) AS latest_entry
    WHERE target_exit_date IS NOT NULL
      AND CAST(target_exit_date AS VARCHAR) <= %s
    ORDER BY symbol
"""


def today_jst_iso() -> str:
    """JST の今日を YYYY-MM-DD で返す（target_exit_date と比べる形）。"""
    return now_jst().date().isoformat()


def _read_due_codes(today_iso: str) -> set[str]:
    """期限が today_iso 以前の買い持ちの銘柄コード（.T を外す）を返す。"""
    with db_connection() as con:
        rows = con.execute(_DUE_SQL, [int(OrderSide.BUY), today_iso]).fetchall()
    return {str(row[0]).replace(".T", "") for row in rows}


def due_horizon_exit_codes(broker: Any) -> set[str]:
    """紙の口座なら、翌朝のホライズン決済で全株を売る保有の銘柄コードを返す。

    紙でない口座は paper_orders の期限で保有を外さないので空を返す。
    """
    if getattr(broker, "broker_name", None) != "paper":
        return set()
    return _read_due_codes(today_jst_iso())
