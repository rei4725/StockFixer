"""日次ルールシグナルの知らせ。

daily.py の行数の上限（600 行）を超えないよう、run_daily_rule_signals から分けた。
"""

from collections import Counter
from typing import Any, Sequence

from src.utils.logger import get_logger

logger = get_logger(__name__)


def notify_rule_signals(
    signals: list,
    market: str,
    trade_stats: dict,
    total: int,
    unavailable: Sequence[Any] = (),
) -> None:
    """シグナルと発注の結果を、ルールの実績を添えて知らせる。失敗はログに残して続ける。

    unavailable は判定できなかった銘柄（RuleSignalBatch.unavailable）で、理由ごとの数にして
    渡す。保有のうち判定できなかった銘柄は trade_stats の unavailable_held_symbols を渡す（#3138）。
    """
    try:
        from src.reporting.discord.discord_utils import send_rule_daily_signals
        from src.scoring.rule_report import load_rule_track_record

        send_rule_daily_signals(
            signals=signals,
            market=market,
            buy_orders=trade_stats["buy_orders"],
            sell_orders=trade_stats["sell_orders"],
            total=total,
            track_record=load_rule_track_record(market),
            skip_reasons=trade_stats.get("skip_reasons"),
            unavailable_reasons=dict(Counter(str(u.reason) for u in unavailable)),
            unavailable_held=trade_stats.get("unavailable_held_symbols"),
        )
    except Exception as e:
        logger.error("ルールシグナル通知失敗: %s", e, exc_info=True)
