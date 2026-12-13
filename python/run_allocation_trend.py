"""
紙の配分戦略（TQQQ と短期債）の記録 allocation_rebalance_log の流れの表を出すスクリプト（#3222。CLI ラッパー）

allocation_rebalance_log を読み、月報の損益曲線と同じ取り方の TQQQ・短期債の終値で、日ごとの
TQQQ・短期債・現金の評価額、評価額、TQQQ の比率、目安（ALLOCATION_STRATEGY_TQQQ_RATIO）からの差、
最高値からの落ち込みの表を CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない
（--output を渡したときだけそのファイルに書く）。建て直しの判定・比率・記録は変えない。
"""

import argparse
import sys
from datetime import datetime

import pandas as pd

from config.settings import (
    ALLOCATION_STRATEGY_BOND_SYMBOL,
    ALLOCATION_STRATEGY_TQQQ_RATIO,
    ALLOCATION_STRATEGY_TQQQ_SYMBOL,
)
from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
from src.reporting.allocation_trend import (
    allocation_trend_window,
    build_allocation_trend,
    format_allocation_trend_markdown,
)
from src.trading.allocation_strategy.equity import _load_price_series
from src.trading.allocation_strategy.repository import list_snapshots
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="紙の配分戦略の TQQQ の比率・目安からの差・最高値からの落ち込みの流れを表にする"
    )
    parser.add_argument(
        "--days", type=int, default=180, help="表にする直近の日数（月報の損益曲線と同じ既定 180）"
    )
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def _today() -> pd.Timestamp:
    return pd.Timestamp(datetime.now().date())


def _build_table(args) -> pd.DataFrame:
    empty_index = pd.DatetimeIndex([])
    empty_prices = pd.Series(dtype=float)
    snapshots = list_snapshots()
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
    return build_allocation_trend(snapshots, tqqq, shy, index, ALLOCATION_STRATEGY_TQQQ_RATIO)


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
