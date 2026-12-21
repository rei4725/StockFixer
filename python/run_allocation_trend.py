"""
紙の配分戦略（TQQQ と短期債）の記録 allocation_rebalance_log の流れの表を出すスクリプト（#3222。CLI ラッパー）

allocation_rebalance_log を読み、月報の損益曲線と同じ取り方の TQQQ・短期債の終値で、日ごとの
TQQQ・短期債・現金の評価額、評価額、TQQQ の比率、目安（ALLOCATION_STRATEGY_TQQQ_RATIO）からの差、
最高値からの落ち込みの表を CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない
（--output を渡したときだけそのファイルに書く）。建て直しの判定・比率・記録は変えない。
--summary を渡すと、期間を通した騰落・最大の落ち込み・年率・Calmar・最高値の日・今の落ち込み・
記録の行の数・最後の実行日時・次の建て直しの期日（最後の行 + 365 × ALLOCATION_STRATEGY_REBALANCE_YEARS
日）の1行の表を出す（#3391）。その1行には、最後の日の TQQQ の比率（last_tqqq_weight）・目安からの差
（last_weight_gap）と、期間の目安からの差の絶対値の最大（max_abs_weight_gap）も並べる（#3793）。
--summary と一緒に --benchmark QQQ を渡すと、同じ期間の指数の買い持ちの騰落・最大の落ち込み・年率を
1行の表の末尾に並べる（#3659）。渡さないときは指数の終値を読まず、その欄は空。
"""

import argparse
import sys
from datetime import datetime
from functools import partial
from typing import Optional

import pandas as pd

from config.settings import (
    ALLOCATION_STRATEGY_BOND_SYMBOL,
    ALLOCATION_STRATEGY_REBALANCE_YEARS,
    ALLOCATION_STRATEGY_TQQQ_RATIO,
    ALLOCATION_STRATEGY_TQQQ_SYMBOL,
)
from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
from src.reporting.allocation_trend import (
    SplitFactor,
    align_benchmark_closes,
    allocation_trend_window,
    build_allocation_summary,
    build_allocation_trend,
    format_allocation_trend_markdown,
)
from src.trading.allocation_strategy.equity import _factor, _load_price_series
from src.trading.allocation_strategy.repository import list_snapshots
from src.trading.allocation_strategy.split_check import fetch_us_splits, unrecorded_steps
from src.trading.paper_drawdown import annualized_return, calmar, max_drawdown
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="紙の配分戦略の TQQQ の比率・目安からの差・最高値からの落ち込みの流れを表にする"
    )
    parser.add_argument(
        "--days", type=int, default=180, help="表にする直近の日数（月報の損益曲線と同じ既定 180）"
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="日ごとの表の代わりに、期間を通した騰落・最大の落ち込み・年率・Calmar と"
        "次の建て直しの期日、最後の日の TQQQ の比率と目安からの差、期間の目安からの差の"
        "絶対値の最大の1行の表を出す",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default=None,
        help="--summary と一緒に使う。同じ期間の指数の買い持ちの騰落・最大の落ち込み・年率を"
        "並べる銘柄（例 QQQ、既定は無し）",
    )
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def _today() -> pd.Timestamp:
    return pd.Timestamp(datetime.now().date())


def _build_table(args) -> pd.DataFrame:
    snapshots = list_snapshots()
    trend = _build_trend(snapshots, args)
    if not args.summary:
        return trend
    equity = trend["equity"].astype(float)
    benchmark = _benchmark_closes(args.benchmark, trend)
    return build_allocation_summary(
        trend,
        snapshots,
        ALLOCATION_STRATEGY_REBALANCE_YEARS,
        max_drawdown=max_drawdown(equity),
        annualized_return=annualized_return(equity),
        calmar=calmar(equity),
        benchmark_symbol=args.benchmark,
        benchmark_total_return=_total_return(benchmark),
        benchmark_max_drawdown=max_drawdown(benchmark),
        benchmark_annualized_return=annualized_return(benchmark),
    )


def _benchmark_closes(symbol: Optional[str], trend: pd.DataFrame) -> pd.Series:
    """表の日付にそろえた指数の終値を返す（#3659）。symbol が無いか表が空なら終値を読まずに空。
    終値が取れなければ WARNING を出して空"""
    if symbol is None or trend.empty:
        return pd.Series(dtype=float)
    start = pd.Timestamp(trend["date"].iloc[0])
    end = pd.Timestamp(trend["date"].iloc[-1])
    closes = _load_price_series(YFinanceMarketDataAdapter(), symbol, start, end)
    aligned = align_benchmark_closes(closes, trend)
    if aligned.empty:
        logger.warning("配分戦略: %s の終値を取れないため指数の欄は空", symbol)
    return aligned


def _total_return(values: pd.Series) -> Optional[float]:
    if values.empty or float(values.iloc[0]) <= 0:
        return None
    return float(values.iloc[-1]) / float(values.iloc[0]) - 1.0


def _build_trend(snapshots, args) -> pd.DataFrame:
    empty_index = pd.DatetimeIndex([])
    empty_prices = pd.Series(dtype=float)
    if not snapshots:
        logger.info("配分戦略の記録が無いため表は空")
        return build_allocation_trend(
            [], empty_prices, empty_prices, empty_index, ALLOCATION_STRATEGY_TQQQ_RATIO
        )
    start, end = allocation_trend_window(snapshots[0].executed_at, _today(), args.days)
    port = YFinanceMarketDataAdapter()
    tqqq = _load_price_series(port, ALLOCATION_STRATEGY_TQQQ_SYMBOL, start, end)
    shy = _load_price_series(port, ALLOCATION_STRATEGY_BOND_SYMBOL, start, end)
    if tqqq is None or shy is None:
        logger.warning("配分戦略: 終値を取れないため表は空")
        return build_allocation_trend(
            [], empty_prices, empty_prices, empty_index, ALLOCATION_STRATEGY_TQQQ_RATIO
        )
    index = pd.bdate_range(start=start, end=end)
    # 株数を分割の比で直す。記録が取れない・記録待ちの段差があれば表を空にする（#3388）
    factors = _split_factors(
        port,
        {ALLOCATION_STRATEGY_TQQQ_SYMBOL: tqqq, ALLOCATION_STRATEGY_BOND_SYMBOL: shy},
        snapshots[0].executed_at,
    )
    if factors is None:
        return build_allocation_trend(
            [], empty_prices, empty_prices, empty_index, ALLOCATION_STRATEGY_TQQQ_RATIO
        )
    return build_allocation_trend(
        snapshots,
        tqqq,
        shy,
        index,
        ALLOCATION_STRATEGY_TQQQ_RATIO,
        tqqq_split_factor=factors[ALLOCATION_STRATEGY_TQQQ_SYMBOL],
        shy_split_factor=factors[ALLOCATION_STRATEGY_BOND_SYMBOL],
    )


def _split_factors(port, prices: dict, first) -> Optional[dict[str, Optional[SplitFactor]]]:
    """銘柄ごとの、executed_at より後の分割の比を返す関数。読み方は get_allocation_equity_curve と
    同じ。記録が取れない・記録待ちの段差があれば WARNING を出して None"""
    factors: dict[str, Optional[SplitFactor]] = {}
    for symbol, series in prices.items():
        record = fetch_us_splits(port, symbol)
        if not isinstance(record, pd.Series):
            logger.warning("配分戦略: %s の分割の記録が取れないため表は空", symbol)
            return None
        steps = unrecorded_steps(series.sort_index().to_frame("Close"), record, first)
        if steps:
            logger.warning(
                "配分戦略: %s に記録待ちの分割の段差（日付と比=%s）があるため表は空", symbol, steps
            )
            return None
        factors[symbol] = partial(_factor, record)
    return factors


def main():
    args = parse_args()
    df = _build_table(args)

    text = (
        df.to_csv(index=False)
        if args.format == "csv"
        else format_allocation_trend_markdown(df) + "\n"
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(
            f"allocation_rebalance_log の流れの表の作成に失敗しました: {e}", exc_info=True
        )
        sys.exit(1)
