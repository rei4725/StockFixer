"""
ルールの採点の行の超過の騰落の表を出すスクリプト（#3281。CLI ラッパー）

DB の rule_signal_outcomes を読み、signal_date で窓を切って、ルール・向き・ホライズンごとの
n と hit_rate と mean_signed_return と n_excess と mean_signed_excess_return の表を
CSV か Markdown で出す。ルールをまたぐ overall の行も出す。
読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from src.reporting.rule_excess_trend import (
    build_rule_excess_trend,
    filter_signal_window,
    format_rule_excess_markdown,
)
from src.scoring.db import load_rule_outcomes_scored
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 日次の採点は全期間を採点し直して上書きするので、scored_at を広く取って全行を読む
_SCORED_SINCE = datetime(2000, 1, 1)


def parse_args():
    parser = argparse.ArgumentParser(description="ルールの採点の行の超過の騰落を表にする")
    parser.add_argument("--market", type=str, default="jp", help="市場（既定 jp）")
    parser.add_argument(
        "--days",
        type=int,
        default=28,
        help="signal_date の窓の日数（既定 28。0 で全期間）",
    )
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    outcomes = load_rule_outcomes_scored(args.market, _SCORED_SINCE, now_utc + timedelta(days=1))
    as_of = datetime.now(ZoneInfo("Asia/Tokyo")).date()
    df = build_rule_excess_trend(filter_signal_window(outcomes, args.days, as_of))

    text = (
        df.to_csv(index=False) if args.format == "csv" else format_rule_excess_markdown(df) + "\n"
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
        logger.critical(f"ルールの超過の騰落の表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
