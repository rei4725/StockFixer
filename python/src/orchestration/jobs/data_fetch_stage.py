"""日次の [1/6] の、全マーケットのデータ取得の段（#3362）。

daily.py からの責務分離（ファイル行数ガード対策）。失敗は知らせて、呼び出し元を止める。
"""

from collections import Counter
from typing import Callable, Optional

from src.orchestration.jobs.common import _handle_stage_error
from src.orchestration.jobs.features_marker import (
    current_code_version,
    record_features_version_if_covered,
)
from src.orchestration.jobs.unavailable_gates import _raise_if_fetch_mostly_unavailable
from src.orchestration.types import PipelineStage
from src.utils.logger import get_logger

logger = get_logger(__name__)


def data_fetch_stage(
    on_error: Optional[Callable[[str], object]] = None,
) -> tuple[list, Counter[str]]:
    """対象の銘柄を読み、全マーケットのデータを取得する（CRITICAL）。

    on_error は失敗の知らせ（日次では send_daily_pipeline_error）。
    戻り値は (対象の銘柄, 市場ごとの銘柄の数)。
    """
    # 1. データ取得（CRITICAL: 失敗時はパイプライン停止 + Discord通知）
    logger.info("[1/6] データ取得開始")
    from src.infrastructure.discord_notification_adapter import DiscordNotificationAdapter
    from src.market_data.pipeline import run_batch_pipeline
    from src.watchlist.batch_runner import load_target_symbols

    market_totals: Counter[str] = Counter()  # [3/6] の jp の欠けの線にも使う（#1438）
    tasks: list = []  # 最後の決算日の取り直しにも使う（#2201）
    # stock_features を作り直すコードの版（夜間の仮の入れ替えが、今の版の特徴量かを見る）
    features_version = current_code_version()
    try:
        tasks = load_target_symbols(include_held=True)
        batch_result = run_batch_pipeline(tasks, notification_port=DiscordNotificationAdapter())
        market_totals = Counter(str(getattr(t, "market", "")) for t in tasks)
        _raise_if_fetch_mostly_unavailable(len(tasks), batch_result, market_totals)
        # 作れなかった銘柄が 1 - MIN_COVERAGE を超えた回は書かない。失敗しても投げない（#1710）
        record_features_version_if_covered(
            features_version, len(tasks), batch_result, market_totals
        )
        logger.info("[1/6] データ取得完了")
    except Exception as e:
        if _handle_stage_error(PipelineStage.CRITICAL, "[1/6] データ取得", e, on_error):
            raise
    return tasks, market_totals
