"""週の成績に、核の allocation（TQQQ と短期債）の紙の評価額の行を足す（#3660）。

allocation は paper_orders に約定を書かず、allocation_rebalance_log に株数と現金を書く。
評価額は allocation_strategy.equity.get_allocation_equity_curve（月報の図と同じ線）を使い、
持ち高の時価は評価額 − その日に有効なスナップショットの現金とする。

- 行は markets と並ぶ cores.allocation に書く。markets の下に置くと、週の読み手が市場として
  数えるため（paper_weekly_trend・paper_weekly_summary は markets の鍵ごとに行を作る）
- 元手は ALLOCATION_STRATEGY_INITIAL_CAPITAL（ドル）で、regime や紙の口座の元手と混ぜない
- 週の騰落・投資比率・約定の数は paper_weekly_regime.regime_core_week と同じ数え方。
  約定の数は週の中のスナップショット（初めの建てと釣り合わせ）の数
- 落ち込みと年率は paper_drawdown.drawdown_fields。ベンチマークは us と同じ ^GSPC の終値
- 記録の始まりより前の週は null
- 週の終わり（米国の暦で week_end 以前の最後の営業日）に TQQQ か短期債の実際の終値が無い週は、
  評価額が前の終値で埋まっているので、週の騰落と落ち込みの欄を null にして WARNING を出す（#3787）
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable, Optional, Sequence

import pandas as pd

from config.settings import ALLOCATION_STRATEGY_INITIAL_CAPITAL
from src.domain.business_days import count_us_business_days_behind
from src.domain.ports import MarketDataPort
from src.trading.allocation_strategy.equity import CLOSE_DAYS_ATTR
from src.trading.paper_drawdown import BenchmarkCloseLoader, benchmark_closes, drawdown_fields
from src.trading.paper_weekly_backfill import ALLOCATION_KEY, CORES_KEY, write_week_file
from src.trading.paper_weekly_regime import RegimeCoreSeries, regime_core_week
from src.utils.logger import get_logger

logger = get_logger(__name__)

# markets と並ぶ、核の戦略の行の置き場と、その中の allocation の鍵（#3660）は
# 見直しも使うため paper_weekly_backfill に置き、ここから re-export する
ALLOCATION_SOURCE = "allocation_rebalance_log"
ALLOCATION_BENCHMARK = "^GSPC"
# 評価額を読む日数。記録の始まりから今日までを全部読む長さ
_HISTORY_DAYS = 3650
_WEEK_FILE = re.compile(r"^\d{4}-W\d{2}\.json$")


def _day(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_localize(None)
    return stamp.normalize()


@dataclass(frozen=True)
class AllocationCoreSeries(RegimeCoreSeries):
    """allocation の系列。close_days は TQQQ と短期債の両方に実際の終値があった日（#3787）。

    None は終値の日が分からない（評価額の attrs に無い）ことを表し、週の終わりを確かめない。
    """

    close_days: Optional[pd.DatetimeIndex] = None


def build_allocation_core_series(
    snapshots: Sequence[Any], equity: pd.Series
) -> Optional[AllocationCoreSeries]:
    """スナップショットと日次の評価額から、評価額と持ち高の時価の系列を作る。無ければ None。"""
    close_days = equity.attrs.get(CLOSE_DAYS_ATTR)
    equity = equity.dropna()
    if not snapshots or equity.empty:
        return None
    ordered = sorted(snapshots, key=lambda s: (_day(s.executed_at), s.id))
    days = [_day(s.executed_at) for s in ordered]
    cash = pd.Series([float(s.cash_after) for s in ordered], index=pd.DatetimeIndex(days))
    # 同じ日に複数あれば最後の行（評価額の線と同じ）
    cash = cash[~cash.index.duplicated(keep="last")]
    cash_on_days = cash.reindex(cash.index.union(equity.index)).ffill().reindex(equity.index)
    gross = (equity - cash_on_days).abs()
    return AllocationCoreSeries(
        equity=equity,
        gross=gross,
        trade_days=tuple(days),
        close_days=pd.DatetimeIndex(close_days) if close_days is not None else None,
    )


def _rounded(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 6)


def _missing_week_end_close(core: RegimeCoreSeries, week_end: pd.Timestamp) -> bool:
    """週の終わり（米国の暦で week_end 以前の最後の営業日）に実際の終値が無ければ True（#3787）。

    week_end 以前の最後の終値の日から week_end までに米国の営業日が残っていれば、
    その営業日の終値が欠けている。終値の日が分からない系列は確かめない。
    """
    close_days = getattr(core, "close_days", None)
    if close_days is None:
        return False
    before = close_days[close_days <= week_end]
    if before.empty:
        return True
    return count_us_business_days_behind(before.max().date(), week_end.date()) > 0


def allocation_week(
    core: RegimeCoreSeries,
    base_day: pd.Timestamp,
    week_start: pd.Timestamp,
    week_end: pd.Timestamp,
    benchmark_close_loader: Optional[BenchmarkCloseLoader] = None,
) -> Optional[dict[str, Any]]:
    """1週の allocation の行を返す。記録の始まりより前の週は None。"""
    week = regime_core_week(core, base_day, week_start, week_end)
    if week is None:
        return None
    missing = _missing_week_end_close(core, week_end)
    if missing:
        logger.warning(
            "核の allocation: 週の終わり %s に TQQQ か短期債の実際の終値が無いため、"
            "週の騰落と落ち込みを null にする",
            week_end.date().isoformat(),
        )
    fields = drawdown_fields(
        None if missing else week.curve,
        benchmark_closes(benchmark_close_loader, ALLOCATION_BENCHMARK, week.curve.index),
    )
    return {
        "source": ALLOCATION_SOURCE,
        "initial_capital": float(ALLOCATION_STRATEGY_INITIAL_CAPITAL),
        "weekly_return": None if missing else _rounded(week.weekly_return),
        "exposure": _rounded(week.exposure),
        "max_exposure": _rounded(week.max_exposure),
        "fills": week.fills,
        "benchmark_ticker": ALLOCATION_BENCHMARK,
        **fields,
    }


def load_allocation_core(market_data_port: MarketDataPort) -> Optional[RegimeCoreSeries]:
    """本番の allocation の評価額を読む。読めなければ None（週の成績に鍵を書かない）。"""
    try:
        from src.trading.allocation_strategy.equity import get_allocation_equity_curve
        from src.trading.allocation_strategy.repository import list_snapshots

        equity = get_allocation_equity_curve(market_data_port, days=_HISTORY_DAYS)
        return build_allocation_core_series(list_snapshots(), equity)
    except Exception:
        logger.error("核の allocation の紙の評価額が読めないため週の成績に載せない", exc_info=True)
        return None


def fill_allocation_weeks(output_dir: str, compute_week: Callable[[date], dict[str, Any]]) -> None:
    """allocation の鍵の無い週のファイルに、計算し直した allocation の行だけを足す（#3660）。

    markets の行と週の元手は書き換えない。記録の前の週は鍵を null で足す。
    計算し直した結果に cores の鍵が無い（評価額が読めない）週は書かない。
    """
    if not os.path.isdir(output_dir):
        return
    for name in sorted(os.listdir(output_dir)):
        if not _WEEK_FILE.match(name):
            continue
        path = os.path.join(output_dir, name)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            cores = data.get(CORES_KEY)
            if isinstance(cores, dict) and ALLOCATION_KEY in cores:
                continue
            week_end = date.fromisoformat(data["end"])
            new_cores = compute_week(week_end + timedelta(days=1)).get(CORES_KEY)
            if not isinstance(new_cores, dict):
                continue
            kept = cores if isinstance(cores, dict) else {}
            data[CORES_KEY] = {**kept, ALLOCATION_KEY: new_cores.get(ALLOCATION_KEY)}
            write_week_file(output_dir, data)
        except Exception:
            logger.error("週の成績の allocation の埋め直し失敗: %s", name, exc_info=True)
