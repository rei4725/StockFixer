"""月次 multibagger の1回の結果を results/multibagger に残す（#3414）。

今までは候補と保有の判定が Discord の知らせとログの件数の1行にしか無く、前の月と
比べられなかった。ここでは回の1回ごとに1件の JSON（ファイル名は JST の日付と時刻。
補完で同じ月に2回あっても前の回を消さない）を書くだけで、返す値・知らせ・台帳には
効かない。知らせの本文（message）は写さない。書けなくても例外は外に出さず、
logger.error に残す。
"""

from __future__ import annotations

import math
import os
from datetime import datetime
from typing import Any, Iterable, Optional

from src.screening.types import MultibaggerCandidate
from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst, to_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

MULTIBAGGER_SUBDIR = "multibagger"

_ACTION_KEYS = (
    "symbol",
    "action",
    "reason",
    "held_fraction",
    "multiple",
    "price",
    "entry_price",
)


def get_multibagger_record_dir() -> str:
    """記録の置き場（results/multibagger）を返す。"""
    return os.path.join(get_results_dir(), MULTIBAGGER_SUBDIR)


def _num(value: Any) -> Optional[float]:
    """数を JSON に載せられる形にする（None・NaN・無限は null）。"""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _candidate_row(candidate: MultibaggerCandidate, prior_symbols: frozenset[str]) -> dict:
    return {
        "symbol": candidate.symbol,
        "score": _num(candidate.multibagger_score),
        "close": _num(candidate.close),
        "revenue_cagr_3y": _num(candidate.revenue_cagr_3y),
        "roe": _num(candidate.roe),
        "prior_row": candidate.symbol in prior_symbols,
    }


def _action_row(action: dict) -> dict:
    row: dict[str, Any] = {}
    for key in _ACTION_KEYS:
        value = action.get(key)
        row[key] = value if key in ("symbol", "action", "reason") else _num(value)
    return row


def build_multibagger_record(
    result: dict, prior_symbols: Iterable[str], stamp: datetime
) -> dict[str, Any]:
    """run_monthly_multibagger_screen の返す dict から記録の中身を組み立てる。"""
    prior = frozenset(prior_symbols)
    return {
        "date": stamp.strftime("%Y-%m-%d"),
        "run_at_jst": stamp.isoformat(),
        "market": result["market"],
        "candidates": [_candidate_row(c, prior) for c in result["new_candidates"]],
        "position_actions": [_action_row(a) for a in result["position_actions"]],
        "skipped_positions": [
            {"symbol": s["symbol"], "reason": s["reason"]} for s in result["skipped_positions"]
        ],
        "screen_failed": bool(result["screen_failed"]),
        "fundamentals": {
            "failed": result["fundamentals_failed"],
            "missing": result["fundamentals_missing"],
            "stale": result["fundamentals_stale"],
        },
        "close_failed": list(result["close_failed"]),
        "notified": bool(result["notified"]),
        "recorded_at": isoformat_utc(),
    }


def write_multibagger_record(
    result: dict,
    prior_symbols: Iterable[str] = (),
    out_dir: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Optional[str]:
    """1回の結果を <out_dir>/<JST の日付>_<JST の時刻>.json に書き、パスを返す（失敗は None）。

    prior_symbols は今回の財務を取れず、前の行で質ゲートを通した銘柄である。
    """
    try:
        stamp = to_jst(now) if now is not None else now_jst()
        payload = build_multibagger_record(result, prior_symbols, stamp)
        target_dir = out_dir if out_dir is not None else get_multibagger_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        path = os.path.join(target_dir, f"{payload['date']}_{stamp.strftime('%H%M%S_%f')}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("月次 multibagger の記録を書けず: %s", e, exc_info=True)
        return None
