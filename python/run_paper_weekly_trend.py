"""
紙の売買の週の成績の流れの表を出すスクリプト（#1862。CLI ラッパー）

results/paper の週ごとの JSON を読み、週・市場ごとの週の騰落率・ベンチマーク・超過の騰落率・
投資比率・計算の印と、週の騰落率と超過の騰落率（印ごと）の複利の累計を CSV か Markdown で出す。
--with-regime を渡したときだけ、右端に紙のレジームレバレッジの週の騰落（regime_weekly_return）を
週で突き合わせて足す（#3177。日次の回の評価額は安値で測った値なので、終値で測るより低めに出ることがある）。
--with-cores を渡したときだけ、核の allocation の週の行（cores.allocation）を market が allocation の
行として足す（#3681）。
読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import os
import sys

import pandas as pd

from src.reporting.cli_output import write_cli_text
from src.reporting.paper_weekly_trend import (
    format_paper_weekly_markdown,
    load_paper_weekly_trend,
)
from src.reporting.regime_leverage_trend import (
    build_regime_leverage_equity_series,
    build_regime_leverage_shares_series,
    build_regime_weekly_returns,
)
from src.trading.regime_leverage_strategy.repository import load_regime_leverage_log
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="紙の売買の週の成績の流れを表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="紙の週の JSON の置き場（省略時は results/paper）",
    )
    parser.add_argument("--market", type=str, default=None, help="この市場の行だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    parser.add_argument(
        "--with-regime",
        action="store_true",
        help=(
            "右端に紙のレジームレバレッジの週の騰落（regime_weekly_return）を週で突き合わせて足す"
            "（regime_leverage_log を読む。日次の回の評価額は安値で測った値なので、"
            "終値で測るより低めに出ることがある）"
        ),
    )
    parser.add_argument(
        "--with-cores",
        action="store_true",
        help=(
            "週のファイルの cores.allocation（核の allocation）の行を market が allocation の行として"
            "足す（累計は allocation の行だけで取る）"
        ),
    )
    return parser.parse_args()


def _with_regime_weekly_return(df: pd.DataFrame) -> pd.DataFrame:
    """紙の週の表の右端に、同じ週の紙のレジームレバレッジの騰落の列を足す（#3177）。"""
    rows = list(load_regime_leverage_log())
    equity = build_regime_leverage_equity_series(rows)
    # 週の境の土日に週次の回の行が無く持ち高のある週は空にするため、持ち高も渡す（#3797）
    shares = build_regime_leverage_shares_series(rows)
    weeks = df[["week", "start", "end"]].drop_duplicates("week").itertuples(index=False)
    regime = build_regime_weekly_returns(equity, [tuple(w) for w in weeks], shares=shares)
    merged = df.merge(regime, on="week", how="left")
    merged.index = df.index
    return merged


def main():
    args = parse_args()
    paper_dir = args.dir or os.path.join(get_results_dir(), "paper")
    df = load_paper_weekly_trend(paper_dir, include_cores=args.with_cores)
    if args.with_regime:
        df = _with_regime_weekly_return(df)
    if args.market:
        df = df[df["market"] == args.market]

    text = (
        df.to_csv(index=False) if args.format == "csv" else format_paper_weekly_markdown(df) + "\n"
    )
    write_cli_text(text, args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"紙の売買の週の成績の流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
