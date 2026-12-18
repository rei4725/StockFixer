"""
指数の流れの戦略の週の段の記録の流れの表を出すスクリプト（#3608。CLI ラッパー）

results/index_strategies_stage の日ごとの JSON を読み、日付・outcome（written・fresh・failed）・
書いたパス・エラー・記録の時刻と、判定に渡した params の鍵ごとの値を1回1行の表にし、
CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない（--output を渡したときだけ
そのファイルに書く）。本番のジョブには組み込まない。
"""

import argparse
import os
import sys

from src.reporting.cli_output import write_cli_text
from src.reporting.index_strategies_stage_trend import (
    format_index_strategies_stage_csv,
    format_index_strategies_stage_markdown,
    load_index_strategies_stage_trend,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="指数の流れの戦略の週の段の記録の流れを表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="記録の置き場（省略時は results/index_strategies_stage）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 回だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "index_strategies_stage")
    df = load_index_strategies_stage_trend(record_dir)
    if args.tail is not None:
        df = df.tail(args.tail).reset_index(drop=True)

    text = (
        format_index_strategies_stage_csv(df)
        if args.format == "csv"
        else format_index_strategies_stage_markdown(df) + "\n"
    )
    write_cli_text(text, args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"指数の流れの戦略の段の記録の表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
