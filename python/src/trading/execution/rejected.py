"""8:50 の送りの答えが断りのとき、発注と数えずに errors に数える（#2297）"""

from typing import Any

from src.utils.logger import get_logger

from .rejection import _is_rejected
from .stats import OrderExecutionStats

logger = get_logger(__name__)


def note_if_rejected(stats: OrderExecutionStats, symbol: str, label: str, result: Any) -> bool:
    """断りなら ERROR を出し errors に1つ足し、銘柄を order_rejected_symbols に残して True を返す。

    呼び手は True のとき、発注の数・回転・保有の数に入れずに次の候補へ進む。
    """
    if not _is_rejected(result):
        return False
    logger.error(
        "[exec] %s が断られた (%s): status=%s reason_code=%s message=%s",
        label,
        symbol,
        result.get("status"),
        result.get("reason_code"),
        result.get("message"),
    )
    stats["errors"] += 1
    stats.setdefault("order_rejected_symbols", []).append(symbol)
    return True
