"""
orchestration BC の型定義。

スケジューラ・ジョブ管理で使用するドメイン型。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

__all__ = [
    "GuardedWeeklyTrainingOutcome",
    "GuardedWeeklyTrainingResult",
    "PipelineStage",
]


class PipelineStage(Enum):
    """パイプライン段階の重要度分類。

    CRITICAL:     失敗時にパイプラインを停止し Discord 通知する。
    NON_CRITICAL: 失敗してもパイプラインを継続し、エラーログのみ記録する。
    RECOVERABLE:  失敗しても継続し、警告ログを記録する（一時的な障害を想定）。
    """

    CRITICAL = "CRITICAL"
    NON_CRITICAL = "NON_CRITICAL"
    RECOVERABLE = "RECOVERABLE"


class GuardedWeeklyTrainingOutcome(Enum):
    """日次の道から週の学習を試みた結果（#2844）。

    ALREADY_DONE:      その週の学習はもう済んでいた。
    PAST_DEADLINE:     決めた時刻（JST）を過ぎていたので学習しなかった。
    ALREADY_ATTEMPTED: 同じ日にもう試みて済んでいないので学び直さなかった（#3915）。
    LOCK_BUSY:         統合モデルのロックが取れなかったので学習しなかった。
    FAILED:            学習が例外で落ちた（外には投げない）。
    TRAINED:           学習した。
    """

    ALREADY_DONE = "already_done"
    PAST_DEADLINE = "past_deadline"
    ALREADY_ATTEMPTED = "already_attempted"
    LOCK_BUSY = "lock_busy"
    FAILED = "failed"
    TRAINED = "trained"


@dataclass(frozen=True)
class GuardedWeeklyTrainingResult:
    """日次の道から週の学習を試みた結果と、日次の予想を続けてよいか（#2844）。"""

    outcome: GuardedWeeklyTrainingOutcome
    continue_daily_prediction: bool = True
