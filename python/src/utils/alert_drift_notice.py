"""ドリフト連続警告（NF-303-3）の知らせを出すかの決め（alert_service の部品、#2438）

I/O も streak の読み書きも持たない。呼び手は alert_service.check_drift_warn_rule で、
alert_service が同じ名前で再公開する。
"""

from __future__ import annotations

DRIFT_WARN_THRESHOLD = 2  # 連続ドリフト警告検出回数（Warn 以上）
# Warn が続く間に知らせ直す条件（#1369）: 前の知らせより割合がこの倍率以上、またはこの回数続いた
DRIFT_RENOTIFY_RATIO = 1.5
DRIFT_RENOTIFY_DAYS = 7


def _parse_fields(raw: str, n: int) -> list[float]:
    """'a|b|c' の形の値を n 個の数に読む。読めなければ 0 を並べる。"""
    parts = raw.split("|")
    try:
        values = [float(p) for p in parts]
    except ValueError:
        return [0.0] * n
    return values + [0.0] * (n - len(values)) if len(values) <= n else values[:n]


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
