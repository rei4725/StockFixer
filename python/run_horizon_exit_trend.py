"""
ホライズン決済の内訳の流れの表を出すスクリプト（#2687。CLI ラッパー）

results/horizon_exit の1回の決済ごとの JSON を読み、1回ごとに1行の表にし、
CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import sys

from src.orchestration.jobs.horizon_exit_record import get_horizon_exit_record_dir
from src.reporting.horizon_exit_trend import (
    format_horizon_exit_csv,
    format_horizon_exit_markdown,
    load_horizon_exit_trend,
    tail_days,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="ホライズン決済の内訳の流れを表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="ホライズン決済の内訳の記録の置き場（省略時は results/horizon_exit）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or get_horizon_exit_record_dir()
    df = load_horizon_exit_trend(record_dir)
    if args.tail is not None:
        df = tail_days(df, args.tail)

    text = (
        format_horizon_exit_csv(df)
        if args.format == "csv"
        else format_horizon_exit_markdown(df) + "\n"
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
        logger.critical(f"ホライズン決済の内訳の流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
