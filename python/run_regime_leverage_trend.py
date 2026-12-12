"""
紙のレジームレバレッジ戦略の記録 regime_leverage_log の流れの表を出すスクリプト（#2094。CLI ラッパー）

regime_leverage_log を読み、日本時間の日付ごとに最後の action と reason・shares・評価額・
建てたときからの増減率・維持率・損切りの値の表を CSV か Markdown で出す。読むだけで、DB にも
ファイルにも書かない（--output を渡したときだけそのファイルに書く）。
日ごとの表の末尾には SPY の値・ドル円・損切りの線までの余地 stop_cushion を出す（#3139）。
日次の回の行（daily_noop）の SPY の値はその日の安値なので、その日の stop_cushion は安値で測った値である。
--trades を渡すと、建てた日・決済の日・決済の理由・評価額・損益の率・保有日数の1往復ごとの表を
出す（#2222）。
--summary を渡すと、始めからの騰落・最大の落ち込み・年率・Calmar・往復と勝ちの数の1行の表を
出す（#3095）。日次の回の行の評価額は安値で測った値なので、落ち込みは終値で測るより深めに出る。
--regime-weeks N を渡すと、記録の代わりに SPY の日足を yfinance から読み、直近 N 週の週の最後の足
ごとに終値・200日線・離れ・ATR14・regime_up の表を出す（#3159）。判定と記録は変えない。
"""

import argparse
import sys
from datetime import datetime, timedelta

import pandas as pd

from config.settings import REGIME_LEVERAGE_SYMBOL
from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
from src.reporting.regime_leverage_trend import (
    build_regime_leverage_equity_series,
    build_regime_leverage_round_trips,
    build_regime_leverage_summary,
    build_regime_leverage_trend,
    build_regime_weeks_table,
    format_regime_leverage_trend_markdown,
)
from src.trading.paper_drawdown import annualized_return, calmar, max_drawdown
from src.trading.regime_leverage_strategy.indicators import build_weekly_frame
from src.trading.regime_leverage_strategy.repository import load_regime_leverage_log
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 200日線は営業日で200本要るので、表に出す週の分に足して取る暦日の日数（判定の読み方と同じ余裕）
_MA200_LOOKBACK_DAYS = 400


def parse_args():
    parser = argparse.ArgumentParser(
        description="紙のレジームレバレッジ戦略の評価額・維持率・判定の理由の流れを表にする"
    )
    parser.add_argument(
        "--since",
        type=datetime.fromisoformat,
        default=None,
        help="executed_at（UTC）がこの日時（YYYY-MM-DD）以後の行だけ読む",
    )
    parser.add_argument(
        "--trades",
        action="store_true",
        help="日ごとの表の代わりに、建ててから決済するまでの1往復ごとの表を出す",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="始めからの騰落・最大の落ち込み・年率・Calmar・往復と勝ちの数の1行の表を出す"
        "（評価額は日次の回の安値で測るため、落ち込みは終値より深めに出る）",
    )
    parser.add_argument(
        "--regime-weeks",
        type=int,
        default=None,
        metavar="N",
        help="記録の代わりに、SPY の直近 N 週の週の最後の足ごとの終値・200日線・離れ・ATR14・"
        "regime_up の表を出す（yfinance から読む）",
    )
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def _load_spy_daily(weeks: int) -> pd.DataFrame:
    end = datetime.now()
    start = end - timedelta(days=_MA200_LOOKBACK_DAYS + weeks * 7)
    df = YFinanceMarketDataAdapter().get_stock_data(
        REGIME_LEVERAGE_SYMBOL, "us", start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    )
    return build_weekly_frame(df)


def _build_table(args) -> pd.DataFrame:
    if args.regime_weeks is not None:
        return build_regime_weeks_table(_load_spy_daily(args.regime_weeks), args.regime_weeks)
    rows = load_regime_leverage_log(since=args.since)
    if args.summary:
        equity = build_regime_leverage_equity_series(rows)
        return build_regime_leverage_summary(
            equity,
            build_regime_leverage_round_trips(rows),
            max_drawdown=max_drawdown(equity),
            annualized_return=annualized_return(equity),
            calmar=calmar(equity),
        )
    if args.trades:
        return build_regime_leverage_round_trips(rows)
    return build_regime_leverage_trend(rows)


def main():
    args = parse_args()
    df = _build_table(args)

    text = (
        df.to_csv(index=False)
        if args.format == "csv"
        else format_regime_leverage_trend_markdown(df) + "\n"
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
        logger.critical(f"regime_leverage_log の流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
