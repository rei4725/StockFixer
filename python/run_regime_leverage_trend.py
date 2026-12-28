"""
紙のレジームレバレッジ戦略の記録 regime_leverage_log の流れの表を出すスクリプト（#2094。CLI ラッパー）

regime_leverage_log を読み、日本時間の日付ごとに最後の action と reason・shares・評価額・
建てたときからの増減率・維持率・損切りの値の表を CSV か Markdown で出す。読むだけで、DB にも
ファイルにも書かない（--output を渡したときだけそのファイルに書く）。
日ごとの表の末尾には SPY の値・ドル円・損切りの線までの余地 stop_cushion を出す（#3139）。
日次の回の行（daily_noop）の SPY の値はその日の安値なので、その日の stop_cushion は安値で測った値である。
建てた後に分割があれば、shares・stop_price_jpy を yfinance の分割の記録で今の単位に直してから
stop_cushion を出し、記録が取れない・記録待ちの段差がある行の stop_cushion は空にする（#3378）。
その右に、持ち高の時価 position_value_jpy（分割で直した株数 × SPY の値 × ドル円）・評価額に対する
倍率 leverage（評価額が 0 以下なら空）・差し引きの現金 net_cash_jpy（評価額 - 持ち高の時価。負は借りて
いる額）を出す（#3892）。持ち高のある行で分割の比・SPY の値・ドル円のどれかが無ければ3列とも空、持ち高
0 の行は 0・0・評価額。日次の回の行の値はその日の安値で測った値で、倍率は建てた後の値動きで設定の
値からずれる。
--trades を渡すと、建てた日・決済の日・決済の理由・評価額・損益の率・保有日数の1往復ごとの表を
出す（#2222）。
--summary を渡すと、始めからの騰落・最大の落ち込み・年率・Calmar・往復と勝ちの数の1行の表を
出す（#3095）。日次の回の行の評価額は安値で測った値なので、落ち込みは終値で測るより深めに出る。
--summary と一緒に --benchmark SPY を渡すと、評価額の日の並びにそろえた指数の終値（休場の日は前の
終値で埋める）から、同じ期間の指数の買い持ちの騰落・最大の落ち込み・年率を1行の表の末尾に並べる
（#3695）。渡さないときは指数の終値を読まず、その欄は空。取れなければ WARNING を出して空にする。
評価額は円建て、指数はドル建ての終値なので為替の分は比べに入らない。
--excursions を渡すと、1往復ごとの最悪と最良の増減率・損切りの線までの最小の余地の表を出す（#3390）。
--regime-weeks N を渡すと、記録の代わりに SPY の日足を yfinance から読み、直近 N 週の週の最後の足
ごとに終値・200日線・離れ・ATR14・regime_up の表を出す（#3159）。判定と記録は変えない。
"""

import argparse
import sys
from datetime import datetime
from typing import Optional

import pandas as pd

from config.settings import REGIME_LEVERAGE_SYMBOL
from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
from src.reporting.cli_output import write_cli_text
from src.reporting.regime_leverage_round_trips import build_regime_leverage_round_trips
from src.reporting.regime_leverage_trend import (
    build_regime_leverage_equity_series,
    build_regime_leverage_summary,
    build_regime_leverage_trend,
    build_regime_weeks_table,
    format_regime_leverage_trend_markdown,
)
from src.reporting.regime_leverage_trip_excursions import build_regime_leverage_trip_excursions
from src.trading.paper_drawdown import (
    annualized_return,
    benchmark_closes,
    calmar,
    default_benchmark_close_loader,
    max_drawdown,
)
from src.trading.regime_leverage_strategy.repository import load_regime_leverage_log
from src.trading.regime_leverage_strategy.service import load_spy_daily_frame
from src.trading.regime_leverage_strategy.split_adjust import split_factor_reader
from src.utils.logger import get_logger

logger = get_logger(__name__)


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
        "--benchmark",
        type=str,
        default=None,
        help="--summary と一緒に使う。同じ期間の指数の買い持ちの騰落・最大の落ち込み・年率を"
        "並べる銘柄（例 SPY、既定は無し。指数はドル建てなので為替の分は比べに入らない）",
    )
    parser.add_argument(
        "--excursions",
        action="store_true",
        help="日ごとの表の代わりに、1往復ごとの最悪と最良の増減率と損切りの線までの最小の余地の"
        "表を出す（評価額と SPY の値は日次の回の安値で測る）",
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
    # 判定と同じ取り方の日足に、表に出す週の分の暦日を足して読む（#3182）
    return load_spy_daily_frame(
        YFinanceMarketDataAdapter(), REGIME_LEVERAGE_SYMBOL, extra_days=weeks * 7
    )


def _build_table(args) -> pd.DataFrame:
    if args.regime_weeks is not None:
        return build_regime_weeks_table(_load_spy_daily(args.regime_weeks), args.regime_weeks)
    rows = load_regime_leverage_log(since=args.since)
    if args.summary:
        equity = build_regime_leverage_equity_series(rows)
        benchmark = _benchmark_closes(args.benchmark, equity)
        return build_regime_leverage_summary(
            equity,
            build_regime_leverage_round_trips(rows),
            max_drawdown=max_drawdown(equity),
            annualized_return=annualized_return(equity),
            calmar=calmar(equity),
            benchmark_symbol=args.benchmark,
            benchmark_total_return=_total_return(benchmark),
            benchmark_max_drawdown=max_drawdown(benchmark),
            benchmark_annualized_return=annualized_return(benchmark),
        )
    if args.trades:
        return build_regime_leverage_round_trips(rows)
    if args.excursions:
        return build_regime_leverage_trip_excursions(rows)
    # 建てた日の単位の株数と損切りの線を、分割の後の行で今の単位に直す（#3378）
    split_factor = split_factor_reader(YFinanceMarketDataAdapter(), REGIME_LEVERAGE_SYMBOL)
    return build_regime_leverage_trend(rows, split_factor=split_factor)


def _benchmark_closes(symbol: Optional[str], equity: pd.Series) -> pd.Series:
    """評価額の日の並びにそろえた指数の終値を返す（#3695）。symbol が無いか評価額が空なら終値を
    読まずに空。終値が取れなければ WARNING を出して空"""
    if symbol is None or equity.empty:
        return pd.Series(dtype=float)
    closes = benchmark_closes(
        default_benchmark_close_loader, symbol, pd.DatetimeIndex(equity.index)
    )
    if closes is None or closes.empty:
        logger.warning("レジームレバレッジ: %s の終値を取れないため指数の欄は空", symbol)
        return pd.Series(dtype=float)
    return closes


def _total_return(values: pd.Series) -> Optional[float]:
    if values.empty or float(values.iloc[0]) <= 0:
        return None
    return float(values.iloc[-1]) / float(values.iloc[0]) - 1.0


def main():
    args = parse_args()
    df = _build_table(args)

    text = (
        df.to_csv(index=False)
        if args.format == "csv"
        else format_regime_leverage_trend_markdown(df) + "\n"
    )
    write_cli_text(text, args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"regime_leverage_log の流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
