"""条件付きアラートルール定義（NF-303）

アラート条件:
  - 日次パイプライン 2 回以上連続失敗
  - 日次損失上限（R-003）が 3 日連続発動
  - ドリフト検知（R-104）が Warn 以上を連続検出
  - /health が degraded 継続（NF-301 前提）
  - 予測出力の健全性（出力 invariant）違反

条件成立時: Discord に詳細アラートを送信
条件非成立時: 何も送信しない
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from src.utils.logger import get_logger
from src.utils.scheduler_failure_count import (
    _DAILY_PIPELINE_JOB_ID,
    SchedulerStateUnreadableError,
    _count_consecutive_pipeline_failures,
)

logger = get_logger(__name__)

NotifierFn = Callable[[str, str, int], bool]

# ---------------------------------------------------------------------------
# 閾値定数
# ---------------------------------------------------------------------------

PIPELINE_FAIL_THRESHOLD = 2  # 連続失敗回数
LOSS_LIMIT_THRESHOLD = 3  # 連続損失上限発動日数
DRIFT_WARN_THRESHOLD = 2  # 連続ドリフト警告検出回数（Warn 以上）
# Warn が続く間に知らせ直す条件（#1369）: 前の知らせより割合がこの倍率以上、またはこの回数続いた
DRIFT_RENOTIFY_RATIO = 1.5
DRIFT_RENOTIFY_DAYS = 7
HEALTH_DEGRADED_THRESHOLD = 2  # 連続 degraded 確認回数
PREDICTION_OUTPUT_THRESHOLD = 1  # 予測出力 invariant はストリークを使わず即発報

# ---------------------------------------------------------------------------
# system_config キー（ストリーク永続化）
# ---------------------------------------------------------------------------

_KEY_LOSS_LIMIT_STREAK = "alert.loss_limit_streak"
_KEY_DRIFT_WARN_STREAK = "alert.drift_warn_streak"
_KEY_DRIFT_STATS = "alert.drift_warn_streak.stats"  # 割合|閾値超過の数|判定した数
_KEY_DRIFT_NOTIFIED = "alert.drift_warn_streak.notified"  # 前の知らせの連続回数|割合
_KEY_HEALTH_DEGRADED_STREAK = "alert.health_degraded_streak"


# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------


class AlertDispatch(Enum):
    """run_conditional_notification の結果。真になるのは SENT だけ（#1609）。"""

    SENT = "sent"
    NOT_SENT = "not_sent"
    FAILED = "failed"

    def __bool__(self) -> bool:
        return self is AlertDispatch.SENT


@dataclass
class AlertResult:
    """1 つのアラートルール評価結果。"""

    rule_id: str
    name: str
    triggered: bool
    consecutive_count: int
    threshold: int
    details: dict = field(default_factory=dict)

    def as_discord_lines(self) -> list[str]:
        status = "🚨 **アラート**" if self.triggered else "✅ 正常"
        lines = [
            f"{status} [{self.rule_id}] {self.name}",
            f"  連続回数: {self.consecutive_count} / 閾値: {self.threshold}",
        ]
        for violation in self.details.get("violations", []):
            lines.append(
                f"  - [{violation.get('id')}] {violation.get('description')} "
                f"(実測 {violation.get('observed')} / 閾値 {violation.get('threshold')})"
            )
        lines.extend(self.details.get("notes", []))
        return lines


# ---------------------------------------------------------------------------
# 内部ヘルパー：system_config ストリーク操作
# ---------------------------------------------------------------------------


class StreakUnreadableError(Exception):
    """連続回数か最後に数えた日を DB から読めない（#2413）。

    行が無い（まだ数えていない）ときの 0 と分けるため、読み込みの例外はこれで投げる。
    """


def _get_streak(key: str) -> int:
    """連続回数を読む。行が無ければ 0、読めなければ StreakUnreadableError を投げる。"""
    try:
        from src.utils.db.system_config import get_config_value

        value = get_config_value(key, "0")
        return int(value or "0")
    except Exception as exc:
        logger.error("ストリーク取得失敗 key=%s: %s", key, exc, exc_info=True)
        raise StreakUnreadableError(f"key={key}: {exc}") from exc


def _set_streak(key: str, value: int) -> None:
    try:
        from src.utils.db.system_config import set_config_value

        set_config_value(key, str(value))
    except Exception as exc:
        logger.error("ストリーク更新失敗 key=%s: %s", key, exc, exc_info=True)


def _get_streak_day(key: str) -> str:
    """最後に数えた日を読む。行が無ければ ""、読めなければ StreakUnreadableError を投げる。"""
    try:
        from src.utils.db.system_config import get_config_value

        return get_config_value(f"{key}.day", "") or ""
    except Exception as exc:
        logger.error("ストリークの日付取得失敗 key=%s: %s", key, exc, exc_info=True)
        raise StreakUnreadableError(f"key={key}.day: {exc}") from exc


def _set_streak_day(key: str, day_key: str) -> None:
    try:
        from src.utils.db.system_config import set_config_value

        set_config_value(f"{key}.day", day_key)
    except Exception as exc:
        logger.error("ストリークの日付更新失敗 key=%s: %s", key, exc, exc_info=True)


def _update_daily_streak(key: str, hit: bool, day_key: str) -> tuple[int, int]:
    """JST の日（day_key）ごとに1回だけ数えてストリークを更新し、(前の日までの値, 新しい値) を返す。

    同じ日の2回目（やり直しの回）は加算せず、前の日までの値にその日の判定を当て直す（#1242）。
    前の日までの値は `<key>.prev`、最後に数えた日は `<key>.day` に置く。
    日付か前の値を読めない日は何も書かず StreakUnreadableError を呼び手に渡す（#2413）。
    """
    if _get_streak_day(key) == day_key:
        base = _get_streak(f"{key}.prev")
    else:
        base = _get_streak(key)
        _set_streak(f"{key}.prev", base)
        _set_streak_day(key, day_key)
    new_value = base + 1 if hit else 0
    _set_streak(key, new_value)
    return base, new_value


def _streak_unreadable_result(
    rule_id: str, name: str, threshold: int, key: str, exc: StreakUnreadableError
) -> AlertResult:
    """連続回数を読めない日を 0 と数えず、そのこと自体を発報する（#924 と同じ形、#2413）。"""
    logger.error("%s: 連続回数を読めない key=%s: %s", rule_id, key, exc)
    return AlertResult(
        rule_id=rule_id,
        name=f"{name}（連続回数を読めない）",
        triggered=True,
        consecutive_count=0,
        threshold=threshold,
        details={"config_key": key, "streak_error": str(exc), "notes": [f"  原因: {exc}"]},
    )


# ---------------------------------------------------------------------------
# ルール 1: 日次パイプライン連続失敗
# ---------------------------------------------------------------------------


def check_pipeline_fail_rule(state_file_path: str | None = None) -> AlertResult:
    """日次パイプライン連続失敗ルールを評価する。

    状態ファイルが読めないときは、連続回数を数えられないこと自体を発報する（#924）。
    """
    try:
        count = _count_consecutive_pipeline_failures(state_file_path)
    except SchedulerStateUnreadableError as exc:
        logger.error("パイプライン連続失敗チェック: スケジューラ状態ファイルが読めない: %s", exc)
        return AlertResult(
            rule_id="NF-303-1",
            name="日次パイプライン連続失敗（スケジューラの状態ファイルが読めない）",
            triggered=True,
            consecutive_count=0,
            threshold=PIPELINE_FAIL_THRESHOLD,
            details={"job_id": _DAILY_PIPELINE_JOB_ID, "state_error": str(exc)},
        )
    triggered = count >= PIPELINE_FAIL_THRESHOLD
    logger.info("パイプライン連続失敗チェック: count=%d triggered=%s", count, triggered)
    return AlertResult(
        rule_id="NF-303-1",
        name="日次パイプライン連続失敗",
        triggered=triggered,
        consecutive_count=count,
        threshold=PIPELINE_FAIL_THRESHOLD,
        details={"job_id": _DAILY_PIPELINE_JOB_ID},
    )


# ---------------------------------------------------------------------------
# ルール 2: 日次損失上限連続発動（R-003）
# ---------------------------------------------------------------------------


def update_loss_limit_streak(triggered: bool, day_key: str) -> int:
    """
    損失上限発動の有無に基づきストリークを更新して返す。

    orchestration 層の run_daily_auto_order() から呼び出す。day_key は JST の今日
    （YYYYMMDD）で、同じ日の2回目は加算しない（#1242）。
    """
    current, new_value = _update_daily_streak(_KEY_LOSS_LIMIT_STREAK, triggered, day_key)
    logger.info("損失上限ストリーク更新: %d → %d", current, new_value)
    return new_value


def check_loss_limit_rule() -> AlertResult:
    """日次損失上限連続発動ルールを評価する。"""
    try:
        count = _get_streak(_KEY_LOSS_LIMIT_STREAK)
    except StreakUnreadableError as exc:
        return _streak_unreadable_result(
            "NF-303-2",
            "日次損失上限（R-003）連続発動",
            LOSS_LIMIT_THRESHOLD,
            _KEY_LOSS_LIMIT_STREAK,
            exc,
        )
    triggered = count >= LOSS_LIMIT_THRESHOLD
    logger.info("損失上限連続チェック: count=%d triggered=%s", count, triggered)
    return AlertResult(
        rule_id="NF-303-2",
        name="日次損失上限（R-003）連続発動",
        triggered=triggered,
        consecutive_count=count,
        threshold=LOSS_LIMIT_THRESHOLD,
        details={"config_key": _KEY_LOSS_LIMIT_STREAK},
    )


# ---------------------------------------------------------------------------
# ルール 3: ドリフト連続警告（R-104）
# ---------------------------------------------------------------------------


def _get_config_str(key: str) -> str:
    try:
        from src.utils.db.system_config import get_config_value

        return get_config_value(key, "") or ""
    except Exception as exc:
        logger.error("設定の取得失敗 key=%s: %s", key, exc, exc_info=True)
        return ""


def _set_config_str(key: str, value: str) -> None:
    try:
        from src.utils.db.system_config import set_config_value

        set_config_value(key, value)
    except Exception as exc:
        logger.error("設定の更新失敗 key=%s: %s", key, exc, exc_info=True)


def _parse_fields(raw: str, n: int) -> list[float]:
    """'a|b|c' の形の値を n 個の数に読む。読めなければ 0 を並べる。"""
    parts = raw.split("|")
    try:
        values = [float(p) for p in parts]
    except ValueError:
        return [0.0] * n
    return values + [0.0] * (n - len(values)) if len(values) <= n else values[:n]


def update_drift_warn_streak(
    warn_detected: bool,
    day_key: str,
    share: float = 0.0,
    n_triggered: int = 0,
    n_evaluated: int = 0,
) -> int:
    """
    ドリフト Warn の有無に基づきストリークを更新して返す。

    orchestration 層の run_daily_drift_check() から呼び出す。warn_detected は閾値超えの割合が
    drift.warn_share 以上の日に真（#1369）。割合・件数・分母は知らせの本文に出すため
    `<key>.stats` に置く。day_key は JST の今日（YYYYMMDD）で、同じ日の2回目は加算しない（#1242）。
    """
    _set_config_str(_KEY_DRIFT_STATS, f"{share:.6f}|{n_triggered}|{n_evaluated}")
    current, new_value = _update_daily_streak(_KEY_DRIFT_WARN_STREAK, warn_detected, day_key)
    logger.info(
        "ドリフト警告ストリーク更新: %d → %d (閾値超過 %d / 判定 %d 銘柄, 割合=%.1f%%)",
        current,
        new_value,
        n_triggered,
        n_evaluated,
        share * 100,
    )
    return new_value


def decide_drift_notice(
    count: int, share: float, notified_count: int, notified_share: float
) -> str:
    """NF-303-3 を今日知らせるかを決め、知らせの種類を返す（知らせないなら ""）。

    notified_count・notified_share は前の知らせの日の連続回数と割合（知らせていなければ 0）。
    Warn が始まった日（start）、前の知らせより割合が DRIFT_RENOTIFY_RATIO 倍以上に悪くなった日
    （worse）、前の知らせから DRIFT_RENOTIFY_DAYS 回続いた日（periodic）、解けた日（resolved）
    だけ知らせる（#1369）。
    """
    if count >= DRIFT_WARN_THRESHOLD:
        # 前の知らせより回数が小さいのは、間で一度 0 に戻って数え直したとき
        if notified_count <= 0 or count < notified_count:
            return "start"
        # 浮動小数の丸めで、ちょうど倍率の日を落とさない
        if share >= notified_share * DRIFT_RENOTIFY_RATIO - 1e-9:
            return "worse"
        if count - notified_count >= DRIFT_RENOTIFY_DAYS:
            return "periodic"
        return ""
    return "resolved" if notified_count > 0 else ""


_DRIFT_NOTICE_NAMES = {
    "start": "ドリフト検知（R-104）連続 Warn",
    "worse": "ドリフト検知（R-104）連続 Warn（前の知らせより悪化）",
    "periodic": "ドリフト検知（R-104）連続 Warn（続いている）",
    "resolved": "ドリフト検知（R-104）連続 Warn が解けた",
}


def check_drift_warn_rule() -> AlertResult:
    """ドリフト連続警告ルールを評価する。

    知らせると決めた日は、覚える値を details["notified_mark"] に載せる。ここでは書かず、
    送れた後に run_conditional_notification が書く（#1609）。
    """
    try:
        count = _get_streak(_KEY_DRIFT_WARN_STREAK)
    except StreakUnreadableError as exc:
        # 読めない日の知らせでは「前の知らせ」の印（notified_mark）を書き換えない
        return _streak_unreadable_result(
            "NF-303-3",
            "ドリフト検知（R-104）連続 Warn",
            DRIFT_WARN_THRESHOLD,
            _KEY_DRIFT_WARN_STREAK,
            exc,
        )
    share, n_triggered, n_evaluated = _parse_fields(_get_config_str(_KEY_DRIFT_STATS), 3)
    notified_count, notified_share = _parse_fields(_get_config_str(_KEY_DRIFT_NOTIFIED), 2)
    kind = decide_drift_notice(count, share, int(notified_count), notified_share)
    mark = "0|0" if kind == "resolved" else f"{count}|{share:.6f}"
    triggered = bool(kind)
    logger.info(
        "ドリフト警告連続チェック: count=%d share=%.1f%% (%d/%d) notice=%s triggered=%s",
        count,
        share * 100,
        int(n_triggered),
        int(n_evaluated),
        kind or "-",
        triggered,
    )
    note = f"  閾値超過 {int(n_triggered)} / 判定 {int(n_evaluated)} 銘柄（割合 {share:.1%}）"
    if notified_count > 0:
        note += f"、前の知らせは連続 {int(notified_count)} 回目・割合 {notified_share:.1%}"
    details = {"config_key": _KEY_DRIFT_WARN_STREAK, "notice": kind, "notes": [note]}
    if kind:
        details["notified_mark"] = mark
    return AlertResult(
        rule_id="NF-303-3",
        name=_DRIFT_NOTICE_NAMES.get(kind, "ドリフト検知（R-104）連続 Warn"),
        triggered=triggered,
        consecutive_count=count,
        threshold=DRIFT_WARN_THRESHOLD,
        details=details,
    )


# ---------------------------------------------------------------------------
# ルール 4: /health degraded 継続（NF-301 前提）
# ---------------------------------------------------------------------------


def update_health_degraded_streak(is_degraded: bool, day_key: str) -> int:
    """
    ヘルスチェック degraded の有無に基づきストリークを更新して返す。

    日次の道で1日1回呼び出す（orchestration/jobs/alert_streaks.py、#940）。day_key は
    JST の今日（YYYYMMDD）で、同じ日の2回目は加算しない（#1242）。
    """
    current, new_value = _update_daily_streak(_KEY_HEALTH_DEGRADED_STREAK, is_degraded, day_key)
    logger.info("ヘルス degraded ストリーク更新: %d → %d", current, new_value)
    return new_value


def check_health_degraded_rule() -> AlertResult:
    """/health degraded 継続ルールを評価する。"""
    try:
        count = _get_streak(_KEY_HEALTH_DEGRADED_STREAK)
    except StreakUnreadableError as exc:
        return _streak_unreadable_result(
            "NF-303-4",
            "/health degraded 継続",
            HEALTH_DEGRADED_THRESHOLD,
            _KEY_HEALTH_DEGRADED_STREAK,
            exc,
        )
    triggered = count >= HEALTH_DEGRADED_THRESHOLD
    logger.info("ヘルス degraded 継続チェック: count=%d triggered=%s", count, triggered)
    return AlertResult(
        rule_id="NF-303-4",
        name="/health degraded 継続",
        triggered=triggered,
        consecutive_count=count,
        threshold=HEALTH_DEGRADED_THRESHOLD,
        details={"config_key": _KEY_HEALTH_DEGRADED_STREAK},
    )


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


# ---------------------------------------------------------------------------
# アラート条件の一括評価
# ---------------------------------------------------------------------------


def evaluate_alert_conditions(
    state_file_path: str | None = None,
    prediction_violation_ids: list[str] | None = None,
    prediction_details: dict | None = None,
) -> list[AlertResult]:
    """
    全アラートルールを評価し、結果リストを返す。

    Args:
        state_file_path: scheduler_queue_state.json のパス（None = デフォルト）
        prediction_violation_ids: 予測出力 invariant の違反 ID。None は未評価を意味する
        prediction_details: 予測出力 invariant の内訳

    Returns:
        AlertResult リスト（triggered=True が優先アラート対象）
    """
    results = [
        check_pipeline_fail_rule(state_file_path),
        check_loss_limit_rule(),
        check_drift_warn_rule(),
        check_health_degraded_rule(),
        check_prediction_output_rule(prediction_violation_ids, prediction_details),
    ]
    triggered_count = sum(1 for r in results if r.triggered)
    logger.info("アラート評価完了: %d/%d 条件成立", triggered_count, len(results))
    return results


# ---------------------------------------------------------------------------
# Discord 通知
# ---------------------------------------------------------------------------


def _send_alert_detail(results: list[AlertResult], notifier: NotifierFn) -> bool:
    """アラート詳細を Discord に送信する。"""
    lines = ["以下の条件が成立しています。確認してください。", ""]
    for r in results:
        if r.triggered:
            lines.extend(r.as_discord_lines())
            lines.append("")

    return notifier("🚨 運用アラート発報（NF-303）", "\n".join(lines).strip(), 0xFF0000)


def _commit_notified_marks(results: list[AlertResult]) -> None:
    """送れた知らせの印を書く（#1609）。送れなかった日は呼ばない。"""
    for r in results:
        mark = r.details.get("notified_mark")
        if r.triggered and mark is not None:
            _set_config_str(_KEY_DRIFT_NOTIFIED, mark)


def run_conditional_notification(
    results: list[AlertResult] | None = None,
    state_file_path: str | None = None,
    notifier: NotifierFn | None = None,
) -> AlertDispatch:
    """
    アラート条件を評価し、成立時のみ詳細アラートを送信する。

    Args:
        results: 評価済みの AlertResult リスト。None の場合は内部で evaluate する。
        state_file_path: scheduler_queue_state.json のパス（None = デフォルト）
        notifier: Discord 送信コールバック（title, message, color） -> bool。None の場合は通知スキップ。

    Returns:
        SENT（送れた）/ NOT_SENT（送るものが無い）/ FAILED（条件が成立して送れなかった）
    """
    if results is None:
        results = evaluate_alert_conditions(state_file_path)

    if notifier is None:
        return AlertDispatch.NOT_SENT

    triggered = [r.rule_id for r in results if r.triggered]

    if triggered:
        logger.warning("アラート条件成立 — 詳細通知を送信します")
        if not _send_alert_detail(results, notifier):
            logger.error("アラート通知の送信に失敗: %s", triggered)
            return AlertDispatch.FAILED
        _commit_notified_marks(results)
        return AlertDispatch.SENT

    logger.info("アラート条件非成立 — 通知は送信しません")
    return AlertDispatch.NOT_SENT
