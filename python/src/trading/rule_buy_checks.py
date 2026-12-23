"""16:30 のルールの新規買いの判定に使う小さな部品（rule_execution の補助）

候補ごとの相関ゲートの測り直し（#3845。8:50 の道の #3599 と同じ形）と、止めた理由の名前を置く。
線の値と窓の日数は config.settings の値をそのまま使い、ここで決めない。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from config.settings import CORRELATION_ENC_THRESHOLD, CORRELATION_WINDOW_DAYS
from src.trading.execution.corr_exits import exclude_exiting
from src.trading.execution.gate_record import RuleGateRecord


def _str_or_none(value: Any) -> str | None:
    """判定の理由を記録に写す。文字列でない値（未設定など）は None にする。"""
    return value if isinstance(value, str) else None


def _stopped_buy_reason(record: RuleGateRecord) -> str:
    """新規買いを手順の手前で止めた理由の名前（記録の skip_reasons の鍵）。"""
    if record.new_buy_step_error is not None:
        return "new_buy_step_error"
    if record.risk_gate_allowed is False:
        return "risk_gate"
    return "allow_new_buys"


def corr_blocks_candidate(
    kept: Sequence[str],
    symbol: str,
    market: str,
    evaluate: Callable[..., Any],
) -> bool:
    """残る保有とこの回に買った銘柄（kept）に候補を足して相関ゲートを測り直し、
    線を割るなら True を返す（#3845。8:50 の order_stages の #3599 と同じ形）。

    kept が空なら測らない（1銘柄では線を割らない）。evaluate は呼び手が渡す
    evaluate_correlation_gate で、テストが呼び手の名前を差し替えられるようにする。
    """
    if not kept:
        return False
    code = str(symbol).replace(".T", "")
    gate = evaluate(
        exclude_exiting([*kept, code], ()),
        market,
        window=CORRELATION_WINDOW_DAYS,
        enc_threshold=CORRELATION_ENC_THRESHOLD,
    )
    return not gate.is_allowed
