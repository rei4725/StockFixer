"""予測出力の健全性（NF-303-5）のルール（alert_service の部品、#2521）

ストリークも DB も使わず、引数だけで決まる。呼び手は alert_service.evaluate_alert_conditions で、
alert_service が同じ名前で import し、その名前空間から呼ぶ。
"""

from __future__ import annotations

from src.utils.alert_types import AlertResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

PREDICTION_OUTPUT_THRESHOLD = 1  # 予測出力 invariant はストリークを使わず即発報


# ---------------------------------------------------------------------------
# ルール 5: 予測出力の健全性（出力 invariant）
# ---------------------------------------------------------------------------


def check_prediction_output_rule(
    violation_ids: list[str] | None,
    details: dict | None = None,
) -> AlertResult:
    """予測出力の不変条件違反を評価する。

    判定ロジック本体は src/prediction/output_invariants.py にある。本モジュールは
    src.utils 層にあり src.prediction を import できない（.importlinter Contract 1）
    ため、プリミティブのみを受け取る。

    Args:
        violation_ids: 違反 ID のリスト。None は「評価が実行されなかった」を意味し、
            違反として扱う。空リストは「評価した結果、違反なし」を意味する。
        details: 評価の内訳（銘柄数・中央値など）

    Returns:
        AlertResult（rule_id="NF-303-5"）
    """
    payload = dict(details or {})

    if violation_ids is None:
        payload["violation_ids"] = ["A-0"]
        payload["note"] = "出力 invariant の評価が実行されなかった"
        # as_discord_lines() は details["violations"] しか描画しない。ここを
        # 空のままにすると、A-0 発報時に Discord 本文へ理由が一切出ず、運用者は
        # 「連続回数: 1 / 閾値: 1」しか受け取れない（I-3 対策）。
        payload["violations"] = [
            {
                "id": "A-0",
                "description": (
                    "出力 invariant の評価が実行されなかった"
                    "（[2.1/5] 出力 invariant 評価ステージで例外が発生した可能性がある。"
                    "ログを確認すること）"
                ),
                "observed": 0.0,
                "threshold": 1.0,
            }
        ]
        logger.warning("予測出力チェック: 評価が実行されていない（違反として扱う）")
        return AlertResult(
            rule_id="NF-303-5",
            name="予測出力の健全性",
            triggered=True,
            consecutive_count=1,
            threshold=PREDICTION_OUTPUT_THRESHOLD,
            details=payload,
        )

    payload["violation_ids"] = list(violation_ids)
    count = len(violation_ids)
    triggered = count >= PREDICTION_OUTPUT_THRESHOLD
    logger.info("予測出力チェック: violations=%d triggered=%s", count, triggered)
    return AlertResult(
        rule_id="NF-303-5",
        name="予測出力の健全性",
        triggered=triggered,
        consecutive_count=count,
        threshold=PREDICTION_OUTPUT_THRESHOLD,
        details=payload,
    )
