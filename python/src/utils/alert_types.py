"""条件付きアラート（NF-303）の結果の型（alert_service の部品、#2521）

ストリークも DB も使わない。呼び手は alert_service と alert_prediction_output で、
alert_service が同じ名前で import して使う。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

NotifierFn = Callable[[str, str, int], bool]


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
