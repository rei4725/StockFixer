"""
朝の目線の記録の日ごとの表を出すスクリプト（#2806。CLI ラッパー）

DB の morning_view_log を読み、1日1行の表（目線・source・先物の向き・答え・当たり）にし、
CSV か Markdown で出す。読むだけで、DB に書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import sys

from src.reporting.morning_view_store import load_view_records
from src.reporting.morning_view_trend import (
    build_morning_view_trend,
    format_morning_view_csv,
    format_morning_view_markdown,
    tail_days,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="朝の目線の記録を日ごとの表にする")
    parser.add_argument("--days", type=int, default=None, help="直近 N 日だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    df = build_morning_view_trend(load_view_records())
    if args.days is not None:
        df = tail_days(df, args.days)

    text = (
        format_morning_view_csv(df)
        if args.format == "csv"
        else format_morning_view_markdown(df) + "\n"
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
        logger.critical(f"朝の目線の記録の表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
