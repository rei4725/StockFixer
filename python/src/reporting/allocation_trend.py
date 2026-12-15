"""紙の配分戦略（TQQQ と短期債）の記録 allocation_rebalance_log を読み返し、日ごとの表を作る（#3222）。

書く側（trading/allocation_strategy/service.py）は、建てたときと建て直したときにだけ1行を足す。
ここでは読むだけで、その日に有効な最新の行の保有の数（*_qty_after）と現金（cash_after）を、
日ごとの終値で評価した表を作る。保有の数の決め方と終値の揃え方は
trading/allocation_strategy/equity.py の build_allocation_equity_series と同じで、分割の比を読む
tqqq_split_factor・shy_split_factor を渡すと各行の株数に executed_at より後の分割の比を掛けてから
評価するので、同じ分割の記録を渡した build_allocation_equity_series と equity の列が一致する（#3388）。
本番のジョブには組み込まない。

- tqqq_weight は tqqq_value / equity、weight_gap は tqqq_weight - target_ratio（目安からの差）。
  equity が 0 以下の日は両方を空にする
- drawdown はそれまでの equity の最高値からの落ち込み 1 - equity / 最高値（0 以上）。
  最高値が 0 以下の日は空にする

BC の独立の契約により trading の型は import せず、同じ名前の属性を持つ行を受け取る。
"""

from datetime import datetime, timedelta
from typing import Callable, Optional, Protocol, Sequence

import pandas as pd

from src.reporting.markdown_table import format_markdown_table

TREND_COLUMNS = [
    "date",
    "tqqq_value",
    "shy_value",
    "cash",
    "equity",
    "tqqq_weight",
    "weight_gap",
    "drawdown",
]

# executed_at を受け取り、その時刻より後の分割の比の積を返す（分割が無ければ 1.0）
SplitFactor = Callable[[datetime], float]


class AllocationSnapshotRow(Protocol):
    """allocation_rebalance_log の1行のうち、表に使う属性（読むだけ）。"""

    @property
    def executed_at(self) -> datetime: ...

    @property
    def tqqq_qty_after(self) -> float: ...

    @property
    def shy_qty_after(self) -> float: ...

    @property
    def cash_after(self) -> float: ...


def allocation_trend_window(
    first_executed_at: datetime, end: pd.Timestamp, days: int
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """表の期間 (start, end) を返す。get_allocation_equity_curve と同じく、最初の行の日と
    end から days 日前の遅いほうを start にする。"""
    first = pd.Timestamp(first_executed_at).normalize()
    return max(first, end - timedelta(days=days)), end


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    if denominator <= 0:
        return None
    return numerator / denominator


def _factor(split_factor: Optional[SplitFactor], since: datetime) -> float:
    return 1.0 if split_factor is None else split_factor(since)


def build_allocation_trend(
    snapshots: Sequence[AllocationSnapshotRow],
    tqqq_prices: pd.Series,
    shy_prices: pd.Series,
    index: pd.DatetimeIndex,
    target_ratio: float,
    tqqq_split_factor: Optional[SplitFactor] = None,
    shy_split_factor: Optional[SplitFactor] = None,
) -> pd.DataFrame:
    """日ごとの TQQQ・短期債・現金の評価額、TQQQ の比率、目安からの差、落ち込みの表を返す。

    snapshots は実行日時の昇順、index は評価する日の DatetimeIndex（昇順・正規化済み）。
    行が無いか index が空なら列だけの空の表を返す。
    *_split_factor を渡すと、各行の株数に executed_at より後の分割の比を掛けてから評価する
    （終値は分割の前の日まで調整された値段で来るため、#3388）。None なら掛けない。
    """
    if not snapshots or index.empty:
        return pd.DataFrame(columns=TREND_COLUMNS)

    tqqq_aligned = tqqq_prices.reindex(index).ffill().bfill()
    shy_aligned = shy_prices.reindex(index).ffill().bfill()
    boundaries = [pd.Timestamp(s.executed_at).normalize() for s in snapshots]
    tqqq_qty = [s.tqqq_qty_after * _factor(tqqq_split_factor, s.executed_at) for s in snapshots]
    shy_qty = [s.shy_qty_after * _factor(shy_split_factor, s.executed_at) for s in snapshots]

    records = []
    peak: Optional[float] = None
    for day in index:
        # day 時点で有効な最新の行（未来の行は使わない）
        active = 0
        for i, boundary in enumerate(boundaries):
            if boundary <= day:
                active = i
            else:
                break
        tqqq_value = tqqq_qty[active] * tqqq_aligned[day]
        shy_value = shy_qty[active] * shy_aligned[day]
        cash = snapshots[active].cash_after
        equity = tqqq_value + shy_value + cash
        peak = equity if peak is None else max(peak, equity)
        weight = _ratio(tqqq_value, equity)
        records.append(
            {
                "date": pd.Timestamp(day).date().isoformat(),
                "tqqq_value": float(tqqq_value),
                "shy_value": float(shy_value),
                "cash": float(cash),
                "equity": float(equity),
                "tqqq_weight": weight,
                "weight_gap": weight - target_ratio if weight is not None else None,
                "drawdown": 1.0 - equity / peak if peak > 0 else None,
            }
        )
    return pd.DataFrame(records, columns=TREND_COLUMNS)


def format_allocation_trend_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（行が無ければ「データなし」）。"""
    return format_markdown_table(df)
