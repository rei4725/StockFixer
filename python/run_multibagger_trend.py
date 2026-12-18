"""
月次 multibagger の記録の流れの表を出すスクリプト（#3590。CLI ラッパー）

results/multibagger の1回1件の JSON を読み、回ごとの表（候補の数・出入り・保有の判定の数など）か、
候補の銘柄ごとの表（載った回の数・最初と最後の日・最後の score）を CSV か Markdown で出す。
読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import os
import sys

from src.reporting.multibagger_trend import (
    build_multibagger_runs,
    build_multibagger_symbols,
    format_multibagger_csv,
    format_multibagger_markdown,
    load_multibagger_records,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="月次 multibagger の候補と保有の判定の流れを表にする"
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="月次 multibagger の記録の置き場（省略時は results/multibagger）",
    )
    parser.add_argument(
        "--table",
        choices=["runs", "symbols"],
        default="runs",
        help="runs は回ごと、symbols は候補の銘柄ごと",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 回の記録だけ使う")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "multibagger")
    records = load_multibagger_records(record_dir)
    if args.tail is not None:
        records = records[-args.tail :] if args.tail > 0 else []
    df = (
        build_multibagger_symbols(records)
        if args.table == "symbols"
        else build_multibagger_runs(records)
    )

    text = (
        format_multibagger_csv(df)
        if args.format == "csv"
        else format_multibagger_markdown(df) + "\n"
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
        logger.critical(f"月次 multibagger の流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
