"""統合モデルの全銘柄予想の完了のログ（#1118）。

予想を出せなかった銘柄を、特徴量が古い・例外・そのほかの理由（現在価格が取れない等）に
分けて出す。例外で落ちた銘柄は WARNING にも並べる。

ログの後に、その回の数と、特徴量が古い銘柄・例外の銘柄の一覧を
results/prediction_coverage/<JST の日付>.json の label ごとの節に残す（#2423）。
同じ節のやり直しは上書きし、別の節は残す。書けなくても例外は出さず、logger.error に残す。
予想の値と古さの判定には効かない。
"""

import json
import os
from typing import TYPE_CHECKING, Any, Sequence

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.prediction.predict_unified import BasePriceSkip

# 完了の行は prediction_pipeline から切り出したもの。本番のログで同じ名前のまま追えるようにする
logger = get_logger("src.prediction.prediction_pipeline")

PREDICTION_COVERAGE_SUBDIR = "prediction_coverage"

# 呼ぶ側の label から記録の節の名前を決める。ここに無い label はそのまま節の名前にする
_SECTION_BY_LABEL = {
    "統合モデル": "production",
    "challenger 統合モデル": "challenger",
}


def log_unified_prediction_summary(
    n_rows: int,
    n_total: int,
    stale_keys: list[tuple[str, str]],
    error_keys: list[tuple[str, str]],
    label: str = "統合モデル",
    all_keys: list[tuple[str, str]] | None = None,
    predicted_keys: list[tuple[str, str]] | None = None,
    base_price_skips: "Sequence[BasePriceSkip] | None" = None,
) -> None:
    """予想を出した数と、出せなかった数を理由ごとに分けてログへ出し、日次の記録に残す。

    label は完了の行の括弧に入れるモデルの呼び名（challenger の影の予想で分ける #1139）。
    all_keys と predicted_keys が両方渡されたときだけ、予想した・古い・例外の銘柄を
    all_keys から引いた残りを other_symbols として節に書く（#2550）。ログの行は変えない。
    base_price_skips が渡されたときだけ、基準の値段で飛ばした理由と足の日・特徴量の日を
    base_price_skips として節に書く（#2895）。
    """
    n_other = n_total - n_rows - len(stale_keys) - len(error_keys)
    logger.info(
        "並列予測完了（%s）: %d/%d銘柄, 特徴量が古いため予想なし: %d銘柄, "
        "例外で予想なし: %d銘柄, そのほかの理由で予想なし: %d銘柄",
        label,
        n_rows,
        n_total,
        len(stale_keys),
        len(error_keys),
        n_other,
    )
    if error_keys:
        logger.warning(
            "例外で予想を出せなかった銘柄: %s",
            ", ".join(f"{market}_{symbol}" for market, symbol in sorted(error_keys)),
        )
    other_keys = None
    if all_keys is not None and predicted_keys is not None:
        accounted = set(predicted_keys) | set(stale_keys) | set(error_keys)
        other_keys = [key for key in all_keys if key not in accounted]
    _write_prediction_coverage(
        n_rows, n_total, stale_keys, error_keys, n_other, label, other_keys, base_price_skips
    )


def _symbols(keys: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"market": str(m), "symbol": str(s)} for m, s in sorted(keys)]


def _skips(skips: "Sequence[BasePriceSkip]") -> list[dict[str, str]]:
    return [
        {
            "market": str(skip.market),
            "symbol": str(skip.symbol),
            "reason": str(skip.reason),
            "bar_day": str(skip.bar_day),
            "feature_day": str(skip.feature_day),
        }
        for skip in sorted(skips, key=lambda skip: (skip.market, skip.symbol))
    ]


def _read_existing(path: str) -> dict[str, Any]:
    """同じ日の記録を読む（無い・壊れているときは空にする。壊れているときは WARNING を出す）。"""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning("予想の回の記録を読めず、空から書き直す（%s）: %s", path, e)
        return {}
    if not isinstance(data, dict):
        logger.warning(
            "予想の回の記録を読めず、空から書き直す（%s）: 中身が dict でない（%s）",
            path,
            type(data).__name__,
        )
        return {}
    return data


def _write_prediction_coverage(
    n_rows: int,
    n_total: int,
    stale_keys: list[tuple[str, str]],
    error_keys: list[tuple[str, str]],
    n_other: int,
    label: str,
    other_keys: list[tuple[str, str]] | None = None,
    base_price_skips: "Sequence[BasePriceSkip] | None" = None,
) -> None:
    """その回の数と抜けた銘柄を label の節に書く（失敗しても例外は出さない）。"""
    try:
        date_key = now_jst().strftime("%Y-%m-%d")
        path = os.path.join(get_results_dir(), PREDICTION_COVERAGE_SUBDIR, f"{date_key}.json")
        payload = _read_existing(path)
        payload["date"] = date_key
        section: dict[str, Any] = {
            "label": label,
            "recorded_at": isoformat_utc(),
            "n_predicted": n_rows,
            "n_total": n_total,
            "n_stale": len(stale_keys),
            "n_error": len(error_keys),
            "n_other": n_other,
            "stale_symbols": _symbols(stale_keys),
            "error_symbols": _symbols(error_keys),
        }
        if other_keys is not None:
            section["other_symbols"] = _symbols(other_keys)
        if base_price_skips is not None:
            section["base_price_skips"] = _skips(base_price_skips)
        payload[_SECTION_BY_LABEL.get(label, label)] = section
        write_json_atomic(path, payload)
    except Exception as e:
        logger.error("予想の回の記録を書けず（%s）: %s", label, e, exc_info=True)
