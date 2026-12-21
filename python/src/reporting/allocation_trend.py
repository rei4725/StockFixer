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

build_allocation_summary は、この表を期間を通した騰落・落ち込み・年率・Calmar と次の建て直しの
期日の1行にする（#3391）。最後の日の TQQQ の比率・目安からの差と、期間の目安からの差の絶対値の
最大も並べる（#3793）。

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


SUMMARY_COLUMNS = [
    "first_date",
    "last_date",
    "days",
    "equity_first",
    "equity_last",
    "total_return",
    "max_drawdown",
    "annualized_return",
    "calmar",
    "peak_date",
    "current_drawdown",
    "snapshots",
    "last_executed_at",
    "next_due_date",
    "last_tqqq_weight",
    "last_weight_gap",
    "max_abs_weight_gap",
    "benchmark_symbol",
    "benchmark_total_return",
    "benchmark_max_drawdown",
    "benchmark_annualized_return",
]


def align_benchmark_closes(closes: Optional[pd.Series], trend: pd.DataFrame) -> pd.Series:
    """指数の終値を表の日付（trend の date）にそろえて返す（#3659）。

    休場の日は前の終値で埋め、表の最初の日より前の終値が無い頭の日は落とす
    （trading/paper_drawdown.py の benchmark_closes と同じそろえ方）。
    終値が None か空、表が空なら空の Series。
    """
    if closes is None or closes.empty or trend.empty:
        return pd.Series(dtype=float)
    index = pd.DatetimeIndex(pd.to_datetime(trend["date"]))
    closes = closes.sort_index()
    aligned = closes.reindex(closes.index.union(index)).ffill().reindex(index)
    return aligned.dropna().astype(float)


def _last_value(values: pd.Series) -> Optional[float]:
    return float(values.iloc[-1]) if not values.empty else None


def build_allocation_summary(
    trend: pd.DataFrame,
    snapshots: Sequence[AllocationSnapshotRow],
    rebalance_years: int,
    max_drawdown: Optional[float],
    annualized_return: Optional[float],
    calmar: Optional[float],
    benchmark_symbol: Optional[str] = None,
    benchmark_total_return: Optional[float] = None,
    benchmark_max_drawdown: Optional[float] = None,
    benchmark_annualized_return: Optional[float] = None,
) -> pd.DataFrame:
    """期間を通した成績と次の建て直しの期日を1行にした表を返す（#3391）。

    trend は build_allocation_trend の表、snapshots は実行日時の昇順の記録の行。
    表か記録が空なら列だけの空の表。落ち込み・年率・Calmar は呼ぶ側が計算した値を受け取る
    （build_regime_leverage_summary と同じ形）。
    peak_date は最高値を付けた日のうち最後の日、current_drawdown は 1 - 最後の評価額 / 最高値
    （最高値が 0 以下なら空）。next_due_date は最後の行の executed_at + 365 × rebalance_years 日の
    日付（trading/allocation_strategy/service.py の期日と同じ数え方）。
    last_tqqq_weight・last_weight_gap は表の最後の日の tqqq_weight・weight_gap、
    max_abs_weight_gap は期間の weight_gap の絶対値の最大で、建て直しまでの間に目安から
    どれだけ傾いたかを読む（#3793）。値の無い日は飛ばし、全部無ければ空。
    benchmark_* は同じ期間の指数の買い持ちの名前・騰落・最大の落ち込み・年率で、呼ぶ側が
    計算した値を受け取る（#3659）。渡されなければ空。
    """
    if trend.empty or not snapshots:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    equity = trend["equity"].astype(float)
    first = float(equity.iloc[0])
    last = float(equity.iloc[-1])
    peak = float(equity.max())
    peak_date = trend["date"][equity.to_numpy() == peak].iloc[-1]
    last_executed_at = snapshots[-1].executed_at
    due_at = last_executed_at + timedelta(days=365 * rebalance_years)
    weights = pd.to_numeric(trend["tqqq_weight"], errors="coerce").dropna()
    gaps = pd.to_numeric(trend["weight_gap"], errors="coerce").dropna()
    record = {
        "first_date": trend["date"].iloc[0],
        "last_date": trend["date"].iloc[-1],
        "days": len(trend),
        "equity_first": first,
        "equity_last": last,
        "total_return": last / first - 1.0 if first > 0 else None,
        "max_drawdown": max_drawdown,
        "annualized_return": annualized_return,
        "calmar": calmar,
        "peak_date": peak_date,
        "current_drawdown": 1.0 - last / peak if peak > 0 else None,
        "snapshots": len(snapshots),
        "last_executed_at": last_executed_at.isoformat(),
        "next_due_date": due_at.date().isoformat(),
        "last_tqqq_weight": _last_value(weights),
        "last_weight_gap": _last_value(gaps),
        "max_abs_weight_gap": float(gaps.abs().max()) if not gaps.empty else None,
        "benchmark_symbol": benchmark_symbol,
        "benchmark_total_return": benchmark_total_return,
        "benchmark_max_drawdown": benchmark_max_drawdown,
        "benchmark_annualized_return": benchmark_annualized_return,
    }
    return pd.DataFrame([record], columns=SUMMARY_COLUMNS, dtype=object)


def format_allocation_trend_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（行が無ければ「データなし」）。"""
    return format_markdown_table(df)
