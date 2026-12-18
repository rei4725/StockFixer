"""約定のやり直しのジョブ（#1008）。

9:05 の約定で当日の行が無く pending に据え置いた注文を、同じ朝のうちに当日始値で約定し直す。
約定の処理そのものと、それを動かすかの判定は daily の run_daily_settle_orders に任せる。
"""

from datetime import datetime

from src.domain.jp_market_holidays import is_jp_business_day
from src.orchestration.jobs.daily import run_daily_settle_orders
from src.orchestration.jobs.settle_notify import (
    raise_if_settle_errors,
    record_held_limit_count,
    take_held_limit_count,
)
from src.utils.japan_time import JAPAN_TIMEZONE
from src.utils.logger import get_logger

logger = get_logger(__name__)

_JST = JAPAN_TIMEZONE

# 約定のやり直しの締め（JST）。この時刻以降の回で残った注文は、翌営業日まで据え置く
SETTLE_RETRY_CUTOFF_JST = (9, 55)


def count_pending_paper_orders() -> int:
    """約定待ち（pending）のペーパートレード注文の件数を返す。"""
    from src.utils.db._connection import _db_connection

    with _db_connection() as con:
        row = con.execute("SELECT COUNT(*) FROM paper_orders WHERE status = 'pending'").fetchone()
    return int(row[0]) if row else 0


def count_held_paper_limit_orders() -> int:
    """引けた足を待つ紙の指値（市場が us でない pending の指値）の件数を返す（#2108・#2287）。"""
    from src.trading.brokers.base import OrderType
    from src.utils.db._connection import _db_connection

    with _db_connection() as con:
        row = con.execute(
            "SELECT COUNT(*) FROM paper_orders WHERE status = 'pending' "
            "AND order_type <> %s AND COALESCE(market, '') <> 'us'",
            [int(OrderType.MARKET)],
        ).fetchone()
    return int(row[0]) if row else 0


def run_daily_settle_retry(now: datetime | None = None) -> None:
    """
    毎営業日 9:15〜9:55 実行: 据え置いた pending 注文の約定をやり直す。
    約定待ちが無ければ約定の処理を動かさない。締めの回で残れば WARNING と知らせを1回出す。
    注文は取り消さない（残った注文は翌営業日まで据え置く）。
    締めの回に例外の注文が残れば、知らせの後にジョブを失敗にする。締めより前の回は後の回が
    約定し直すので失敗にせず、当日の行が無いだけの据え置きも失敗にしない（#1565）。
    引けた足を待つ紙の指値だけが残った回は、WARNING と知らせを出さず INFO にする（#2287）。
    引けた足を待つのは、場中の足で指値未達のため据え置いた指値だけと数える（#2307）。
    東証の休場日の締めの回は、残りを当日の行が無いに数えず休場日の据え置きとする（#3601）。
    """
    now_jst = (now or datetime.now(_JST)).astimezone(_JST)
    is_final = (now_jst.hour, now_jst.minute) >= SETTLE_RETRY_CUTOFF_JST

    pending_count = count_pending_paper_orders()
    if pending_count == 0:
        logger.info("約定待ちの注文が無いため約定のやり直しをスキップ")
        return

    logger.info("=== 約定のやり直し: 約定待ち %d 件 ===", pending_count)
    record_held_limit_count(None)  # 前の回の件数を、この回の数えに持ち越さない
    # 約定が0件の回は完了の知らせを出さない（9:05 の分と重ねない。#1047）
    errors = run_daily_settle_orders(notify_when_none=False)
    held_this_run = take_held_limit_count()

    if not is_final:
        return

    remaining = count_pending_paper_orders()
    if remaining <= 0:
        return

    # 例外で残した分を、当日の行が無い据え置きと分けて出す（#1088）
    errors = min(errors, remaining)
    # 引けた足を待つ紙の指値は欠けではないので、当日の行が無いから外して別に出す（#2287）
    # 引け待ちは、この回が場中の足で指値未達のため据え置いた分だけ。当日の行が無い・株価が
    # 取れない・NaN・分割の比の食い違いで残った指値は、当日の行が無いに入れる（#2307）。
    # この回の件数が残っていないとき（約定の処理を差し替えた場合）は DB の指値の件数を使う
    held_limit = count_held_paper_limit_orders()
    if held_this_run is not None:
        held_limit = min(held_limit, held_this_run)
    held_limit = min(held_limit, remaining - errors)
    missing = remaining - errors - held_limit
    cutoff = f"{SETTLE_RETRY_CUTOFF_JST[0]}:{SETTLE_RETRY_CUTOFF_JST[1]:02d}"
    held_note = f"指値の引け待ち {held_limit} 件（翌営業日の 9:05 に引けた足で判定）"
    # 東証の休場日は当日の行が来ないので、残りは欠けではなく休場日の据え置きと数える（#3601）
    if not is_jp_business_day(now_jst.date()):
        holiday_held = missing
        missing = 0
        held_note += f"、休場日の据え置き {holiday_held} 件"
    if missing == 0 and errors == 0:
        logger.info(
            "[paper] 締め %s の約定待ちの残りは%sだけ。翌営業日まで据え置く", cutoff, held_note
        )
        raise_if_settle_errors(errors)
        return
    message = (
        f"締め {cutoff} を過ぎても"
        f"約定待ちの注文が {remaining} 件残った（当日の行が無い {missing} 件、"
        f"約定処理の例外 {errors} 件、{held_note}）。翌営業日まで据え置く"
    )
    logger.warning("[paper] %s", message)
    try:
        from src.reporting.discord.discord_utils import send_webhook_notification

        send_webhook_notification("⚠️ ペーパートレード約定待ちの残り", message, color=0xFFA500)
    except Exception as e:
        logger.error("約定待ちの残りの通知失敗: %s", e, exc_info=True)
    raise_if_settle_errors(errors)
