"""
週の講評の記録の流れの表を出すスクリプト（#2983。CLI ラッパー）

results/weekly_review の週ごとの JSON を読み、週の月曜・記録の時刻・モデル・講評の有無・
講評の字数・要約の字数を週ごとに1行の表にし、CSV か Markdown で出す。
--week を渡したときは、その週の講評と要約の文をそのまま出す。
読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
本番のジョブには組み込まない。
"""

import argparse
import os
import sys

from src.reporting.weekly_review_trend import (
    build_weekly_review_trend,
    find_week,
    format_week_text,
    format_weekly_review_csv,
    format_weekly_review_markdown,
    read_weekly_review_files,
    tail_weeks,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="週の講評の記録の流れを表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="記録の置き場（省略時は results/weekly_review）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 週だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument(
        "--week",
        type=str,
        default=None,
        help="その週（YYYY-MM-DD の月曜）の講評と要約の文をそのまま出す",
    )
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "weekly_review")
    records = read_weekly_review_files(record_dir)

    if args.week is not None:
        data = find_week(records, args.week)
        text = f"記録なし: {args.week}\n" if data is None else format_week_text(args.week, data)
    else:
        df = build_weekly_review_trend(records)
        if args.tail is not None:
            df = tail_weeks(df, args.tail)
        if args.format == "csv":
            text = format_weekly_review_csv(df)
        else:
            text = format_weekly_review_markdown(df) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"週の講評の流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
