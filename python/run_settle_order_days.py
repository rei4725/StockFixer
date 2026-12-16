"""
紙の約定の回の記録を注文ごとにまとめた表を出すスクリプト（#3413。CLI ラッパー）

results/settle の回ごとの JSON を読み、注文ごとに銘柄・売り買い・載った回数と日数・最初と最後の
回の時刻・最後の行き先と理由・据え置きだった回数の表にして CSV か Markdown で出す。読むだけで、
DB にもファイルにも書かない（--output を渡したときだけ書く）。本番のジョブには組み込まない。
"""

import argparse
import sys

from src.orchestration.jobs.settle_record import get_settle_record_dir
from src.reporting.settle_order_days import (
    format_settle_order_days_csv,
    format_settle_order_days_markdown,
    load_settle_order_days,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="紙の約定の回の記録を注文ごとに表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="紙の約定の回の記録の置き場（省略時は results/settle）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日の記録だけ読む")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or get_settle_record_dir()
    df = load_settle_order_days(record_dir, tail=args.tail)

    text = (
        format_settle_order_days_csv(df)
        if args.format == "csv"
        else format_settle_order_days_markdown(df) + "\n"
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
        logger.critical(f"紙の約定の回の注文ごとの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
