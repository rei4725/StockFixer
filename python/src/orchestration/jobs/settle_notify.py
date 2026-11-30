"""ペーパートレードの約定の知らせ（#1088 で daily の run_daily_settle_orders から分けた）

完了の知らせとは別に、例外で約定できなかった注文の件数を、当日の行が無い据え置きと分けて知らせる。
"""

from typing import Any, Mapping, Optional, Sequence

from src.orchestration.job_errors import NonRetryableJobError
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 直前の紙の約定の回で、場中の足で指値未達のため引け待ちに据え置いた件数（#2307）。
# 約定の回が走っていなければ None
_last_held_limit: Optional[int] = None


def record_held_limit_count(count: Optional[int]) -> None:
    """約定の回が引け待ちに据え置いた指値の件数を残す（None で消す）"""
    global _last_held_limit
    _last_held_limit = None if count is None else int(count)


def take_held_limit_count() -> Optional[int]:
    """残した引け待ちの指値の件数を取り出して消す。残っていなければ None"""
    global _last_held_limit
    count, _last_held_limit = _last_held_limit, None
    return count


def notify_settle_result(
    settled_count: int,
    error_count: int,
    notify_when_none: bool,
    settled: Optional[Sequence[Mapping[str, Any]]] = None,
) -> int:
    """約定の完了と例外の件数を知らせ、例外の件数を返す。settled があれば明細も出す（#1876）"""
    try:
        from src.orchestration.jobs.trade_lines import safe_settled_trade_lines
        from src.reporting.discord.discord_utils import send_daily_settle_completion

        if settled_count or notify_when_none:  # Discord 完了通知。やり直しの0件の回は出さない #1047
            send_daily_settle_completion(
                settled_count=settled_count, details=safe_settled_trade_lines(settled)
            )
    except Exception as e:
        logger.error("約定処理完了通知失敗: %s", e, exc_info=True)

    if error_count <= 0:
        return 0
    message = (
        f"約定処理の例外で約定できなかった注文が {error_count} 件ある。"
        "書きかけは戻して pending のまま据え置いた（当日の行が無い据え置きとは別）"
    )
    try:
        from src.reporting.discord.discord_utils import send_webhook_notification

        send_webhook_notification("❌ ペーパートレード約定処理エラー", message, color=0xFF0000)
    except Exception as e:
        logger.error("約定処理エラーの通知失敗: %s", e, exc_info=True)
    return error_count


def raise_if_settle_errors(error_count: int) -> None:
    """例外で約定できなかった注文が残ればジョブを失敗にする（#1565）

    知らせは済んでいるので、やり直して同じ知らせを重ねないよう NonRetryableJobError を投げる。
    """
    if error_count > 0:
        raise NonRetryableJobError(f"約定処理の例外で約定できなかった注文が {error_count} 件ある")
