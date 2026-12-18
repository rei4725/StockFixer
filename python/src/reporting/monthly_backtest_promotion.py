"""月報の「夜間の仮の入れ替え」の節（#3573）。

夜間の仮の入れ替えの記録（results/backtest_promotion の YYYYMMDD_HHMMSS.json、同じ秒なら
YYYYMMDD_HHMMSS_<n>.json、orchestration/jobs/backtest_promotion_job.py）は回ごとの表
（backtest_promotion_trend.py）でしか読めず、月のうち何晩比べて何晩入れ替え、何晩が
not_comparable で流れたかを月報から読めなかった。ここでは読むだけで、ファイル名の日付が
対象の月に入る記録を1晩ずつ数える。

- 読むのは名前の形に合うファイルだけで、state.json などは読まない
- 読めないもの・dict でないものは警告を出して飛ばす（json_reports.read_listed_json_files）
- outcome は夜間ジョブの5つの値をこの順に、0 晩でも出す。ほかの値は出た順に後ろに足し、
  文字列でない・鍵の無いものは null と数える
- swapped・swap_undone は値が true の夜だけを数える
- monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない
"""

from __future__ import annotations

import re

from src.reporting.json_reports import bool_or_none, read_listed_json_files, text_or_none
from src.utils.logger import get_logger

logger = get_logger(__name__)

BACKTEST_PROMOTION_SECTION = "## 夜間の仮の入れ替え"
_NO_DATA = "データなし"
_FILE_PATTERN = re.compile(r"^(\d{4})(\d{2})\d{2}_\d{6}(?:_\d+)?\.json$")
# 夜間ジョブの outcome の値（backtest_promotion_job.py の WON〜SKIPPED）
_OUTCOMES: tuple[str, ...] = ("won", "lost", "not_comparable", "failed", "skipped")
_NULL = "null"
_HEADER = "| outcome | 夜の数 |"
_SEPARATOR = "|---|---|"


def _month_records(record_dir: str, target_month: str) -> list[dict]:
    records: list[dict] = []
    for name, data in read_listed_json_files(
        record_dir, _FILE_PATTERN, "仮の入れ替えの記録", logger
    ):
        match = _FILE_PATTERN.match(name)
        if match is not None and f"{match.group(1)}-{match.group(2)}" == target_month:
            records.append(data)
    return records


def backtest_promotion_lines(record_dir: str, target_month: str) -> list[str]:
    """ファイル名の日付が target_month（YYYY-MM）に入る記録を数え、節の行を返す。"""
    lines = [BACKTEST_PROMOTION_SECTION, ""]
    records = _month_records(record_dir, target_month)
    if not records:
        return lines + [_NO_DATA, ""]
    counts: dict[str, int] = {outcome: 0 for outcome in _OUTCOMES}
    for record in records:
        outcome = text_or_none(record.get("outcome")) or _NULL
        counts[outcome] = counts.get(outcome, 0) + 1
    swapped = sum(1 for r in records if bool_or_none(r.get("swapped")) is True)
    undone = sum(1 for r in records if bool_or_none(r.get("swap_undone")) is True)
    rows = [f"| {outcome} | {count} |" for outcome, count in counts.items()]
    return lines + [
        _HEADER,
        _SEPARATOR,
        *rows,
        f"| 計 | {len(records)} |",
        "",
        f"入れ替えた夜（swapped）: {swapped}、入れ替えを取り消した夜（swap_undone）: {undone}",
        "",
    ]
