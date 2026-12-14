"""
ルールのシグナルの向きの日ごとの表を出すスクリプト（#3282。CLI ラッパー）

rule_daily_signals を直近 --days 日分読み、日・ルールごとの買い・売り・見送りの数と売りの割合の
表を CSV か Markdown で出す。同じ日のルールをまたぐ all の行も出す。
読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from src.reporting.rule_signal_direction_trend import (
    build_rule_signal_direction_trend,
    format_rule_signal_direction_csv,
    format_rule_signal_direction_markdown,
    window_start,
)
from src.scoring.db import load_rule_signals
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="ルールのシグナルの向きを日・ルールごとに表にする")
    parser.add_argument("--market", type=str, default="jp", help="市場（既定 jp）")
    parser.add_argument("--days", type=int, default=28, help="直近 N 日（既定 28）")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    today = datetime.now(ZoneInfo("Asia/Tokyo")).date()
    start = window_start(today, args.days)
    signals = load_rule_signals(args.market, start)
    df = build_rule_signal_direction_trend(signals, start=start)

    if args.format == "csv":
        text = format_rule_signal_direction_csv(df)
    else:
        text = format_rule_signal_direction_markdown(df) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"ルールのシグナルの向きの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
