"""
Challenger の影の予想の向きの日次の記録の流れの表を出すスクリプト（#2517。CLI ラッパー）

results/challenger_direction の日ごとの JSON を読み、偏った市場と市場ごとの上げの割合・数を
日ごとに1行の表にし、CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない
（--output を渡したときだけそのファイルに書く）。本番のジョブには組み込まない。
"""

import argparse
import os
import sys

from src.reporting.challenger_direction_trend import (
    format_challenger_direction_csv,
    format_challenger_direction_markdown,
    load_challenger_direction_trend,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Challenger の影の予想の向きの日次の記録の流れを表にする"
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="記録の置き場（省略時は results/challenger_direction）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "challenger_direction")
    df = load_challenger_direction_trend(record_dir)
    if args.tail is not None:
        df = df.tail(args.tail).reset_index(drop=True)

    text = (
        format_challenger_direction_csv(df)
        if args.format == "csv"
        else format_challenger_direction_markdown(df) + "\n"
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
        logger.critical(f"Challenger の向きの流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
