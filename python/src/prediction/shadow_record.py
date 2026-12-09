"""週の学習の影の比べと昇格ゲートの結果を、ISO 週の名前の JSON に書く（#1503）。

置き場: results/accuracy/shadow/<ISO 年>-W<週>.json（同じ週のやり直しは上書きする）。
challenger の勝ち負けと昇格を飛ばした理由に関わらず、毎週1本書く。
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SHADOW_KEYS = (
    "challenger_trained_at",
    "production_changed_at",
    "window_days",
    # 発注する市場 jp の日の数。窓の下限はこの数で判定する（#2942）
    "window_days_jp",
    "production_hit_rate",
    "production_sharpe",
    "challenger_hit_rate",
    "challenger_sharpe",
    "n_production",
    "n_challenger",
    "challenger_wins",
    "challenger_prediction_std",
    "challenger_constant",
)

# 勝ちの条件に使う順位相関と、条件の版（#1985）。比べる行があった週の結果にだけあるので、
# 結果に載っているときだけ写す。win_rule で物差しを変えた前後の週を見分ける
_RANK_KEYS = (
    "production_daily_rank_corr",
    "challenger_daily_rank_corr",
    "win_rule",
    # 順位相関の Newey-West の t と日数（全体と市場ごと、#2519）。判定には使わない
    "production_daily_rank_corr_t",
    "production_daily_rank_corr_n_days",
    "production_daily_rank_corr_by_market",
    "challenger_daily_rank_corr_t",
    "challenger_daily_rank_corr_n_days",
    "challenger_daily_rank_corr_by_market",
    # 値の元になった別々の取引日の数（#2941）。判定には使わない
    "production_daily_rank_corr_n_trading_days",
    "challenger_daily_rank_corr_n_trading_days",
)


def new_weekly_shadow_record(days: int) -> dict[str, Any]:
    """欄をすべて持つ空の記録を返す。days は影の比べの読む日数。"""
    record: dict[str, Any] = {
        "shadow_evaluated": False,
        "shadow_failed": False,
        "shadow_error": None,
        "days": days,
        "fresh_challengers": [],
        "gate_evaluated": False,
        "gate_skipped_reason": None,
        "gate_failed": False,
        "eligible": None,
        "reason": None,
        "promoted": False,
    }
    for key in _SHADOW_KEYS:
        record[key] = None
    return record


def apply_shadow_result(record: dict[str, Any], result: dict) -> None:
    """evaluate_shadow_models() の結果を記録に写す。"""
    record["shadow_evaluated"] = True
    for key in _SHADOW_KEYS:
        record[key] = result.get(key)
    for key in _RANK_KEYS:
        if key in result:
            record[key] = result[key]


def weekly_shadow_record_path(now: datetime, results_dir: Optional[str] = None) -> Path:
    """now の ISO 週の記録のパスを返す。"""
    year, week, _ = now.isocalendar()
    base = Path(results_dir if results_dir is not None else get_results_dir())
    return base / "accuracy" / "shadow" / f"{year}-W{week:02d}.json"


def save_weekly_shadow_record(
    record: dict[str, Any],
    now: Optional[datetime] = None,
    results_dir: Optional[str] = None,
) -> str:
    """記録を ISO 週の名前の JSON に書き、ファイルのパスを返す。"""
    now = now or datetime.now(timezone.utc)
    dest = weekly_shadow_record_path(now, results_dir)

    year, week, _ = now.isocalendar()
    payload = {"week": f"{year}-W{week:02d}", "written_at": now.isoformat(), **record}
    # 書く途中で落ちても半端なファイルを残さない（#2489）
    write_json_atomic(dest, payload)

    logger.info("影の比べの記録を保存: %s", dest)
    return str(dest)


class ShadowRecordUnreadableError(Exception):
    """週の影の比べの記録のファイルが在るのに読めない（#2449）。"""


def load_weekly_shadow_record(
    now: Optional[datetime] = None, results_dir: Optional[str] = None
) -> Optional[dict[str, Any]]:
    """now の ISO 週の記録を読む。無ければ None を返す（#1798）。

    在るのに読めない・中身が dict でないときは ShadowRecordUnreadableError を投げ、
    無いときと分ける（#2449）。
    """
    now = now or datetime.now(timezone.utc)
    path = weekly_shadow_record_path(now, results_dir)
    if not path.exists():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ShadowRecordUnreadableError(f"影の比べの記録を読めない: {path}") from e
    if not isinstance(loaded, dict):
        raise ShadowRecordUnreadableError(f"影の比べの記録が dict でない: {path}")
    return loaded


def carry_over_weekly_shadow_record(
    earlier: dict[str, Any], now: Optional[datetime] = None
) -> dict[str, Any]:
    """同じ週の前の回の記録を、やり直しの数と最後の回の時刻を足して引き継ぐ（#1798）。

    compared_at は前の回が影の比べを済ませた時刻（その回の written_at）である。
    """
    now = now or datetime.now(timezone.utc)
    record = {k: v for k, v in earlier.items() if k not in ("week", "written_at")}
    record["compared_at"] = earlier.get("compared_at") or earlier.get("written_at")
    record["retry_count"] = int(earlier.get("retry_count") or 0) + 1
    record["last_run_at"] = now.isoformat()
    return record
