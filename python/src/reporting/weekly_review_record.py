"""週次の Claude の講評と、Claude に渡した要約の文を残す（#2936）。

results/weekly_review/<week_start>.json に、講評の文と要約の文を並べて書き、
前の週の懸念点と推奨アクションを、渡した数字と並べて読み返せるようにする。
講評の生成・Discord の本文・週次レポートのジョブの成否は変えない（見える化だけ）。
"""

import json
import os
from datetime import datetime
from typing import Optional

import pandas as pd

from config.settings import LLM_REVIEW_MODEL
from src.reporting.llm_review import _build_metrics_digest
from src.utils.japan_time import isoformat_utc
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SUBDIR = "weekly_review"


def _digest_or_none(
    accuracy_df: Optional[pd.DataFrame],
    diff_summary: Optional[dict],
    horizon: int,
    changed_at: Optional[datetime] = None,
    drift_df: Optional[pd.DataFrame] = None,
) -> Optional[str]:
    """llm_review が Claude に渡すのと同じ要約の文。精度の表が空か None なら None"""
    if accuracy_df is None or accuracy_df.empty:
        return None
    return _build_metrics_digest(
        accuracy_df, diff_summary, horizon, changed_at=changed_at, drift_df=drift_df
    )


def write_weekly_review_record(
    week_start: str,
    accuracy_df: Optional[pd.DataFrame],
    diff_summary: Optional[dict],
    horizon: int,
    review: Optional[str],
    *,
    changed_at: Optional[datetime] = None,
    drift_df: Optional[pd.DataFrame] = None,
) -> None:
    """週の講評と要約の文を results/weekly_review/<week_start>.json に書く。

    補完の回は同じ週を上書きする。書けなくても例外は外に出さず ERROR を残す。

    Args:
        week_start: 報告の週の月曜（JST の ISO 日付）
        accuracy_df: generate_weekly_review に渡した精度の表
        diff_summary: generate_weekly_review に渡した paper/real 乖離のサマリー
        horizon: 対象ホライズン
        review: generate_weekly_review が返した講評。無い週は None
        changed_at: generate_weekly_review に渡した production の版の境（任意）
        drift_df: generate_weekly_review に渡した要注意の行の判定の表（任意、#3878）
    """
    try:
        from src.utils.data_path_utils import get_results_dir

        payload = {
            "week_start": week_start,
            "recorded_at": isoformat_utc(),
            "model": LLM_REVIEW_MODEL,
            "review": review,
            "digest": _digest_or_none(accuracy_df, diff_summary, horizon, changed_at, drift_df),
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        target_dir = os.path.join(get_results_dir(), _SUBDIR)
        os.makedirs(target_dir, exist_ok=True)
        with open(os.path.join(target_dir, f"{week_start}.json"), "w", encoding="utf-8") as f:
            f.write(text)
    except Exception:
        logger.error("週の講評の記録を書けず: week_start=%s", week_start, exc_info=True)
