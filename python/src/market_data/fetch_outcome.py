"""
取得の結果の形を作る小さな関数（#3244 で pipeline.py から移した）

外の I/O を呼ばない。pipeline.py が同じ名前で import し直して使う。
"""

from typing import Optional

import pandas as pd

from src.domain.business_days import count_business_days_behind
from src.market_data.quality_check import QualityCheckResult, price_step_issue
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _raw_only_result(market: str, symbol: str, raw_data_to_save) -> Optional[tuple]:
    """特徴量を作れなかった銘柄の結果を返す。保存を任された足が無ければ None。"""
    if raw_data_to_save is None or raw_data_to_save.empty:
        return None
    return (market, symbol, None, raw_data_to_save, None)


def _price_step_result(market: str, symbol: str, steps: list, raw_data_to_save) -> tuple:
    """段差の足が残る銘柄を、特徴量なし・品質の WARNING つきの結果にする（#1386）。"""
    issue = price_step_issue(steps)
    logger.warning(f"[品質チェック] {market}/{symbol}: {issue.detail}")
    quality = QualityCheckResult(market=market, symbol=symbol, passed=True, issues=[issue])
    return (market, symbol, None, raw_data_to_save, quality)


def _count_weekdays_behind(db_latest_date: pd.Timestamp, end_date: str, market: str = "us") -> int:
    """
    DB の最新の足の翌日から end_date（YYYY-MM-DD）までの、足りない営業日の数を返す。

    end_date までに数えるのは、あるべき最新の営業日までに数えるのと同じ数になる。
    jp は東証の休場日も除き（#1105）、ほかの市場は土日だけを除く（祝日は数え分けない）。
    """
    return count_business_days_behind(db_latest_date.date(), pd.Timestamp(end_date).date(), market)
