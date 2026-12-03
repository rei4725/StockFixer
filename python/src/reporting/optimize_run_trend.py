"""results/optimize_runs の週の最適化の回の記録を読み返し、回ごとに1行の表を作る（#2516）。

書く側（orchestration/jobs/optimize_run_record.py、#2479）は回ごとに1件の JSON
（名前は開始の UTC の時刻 YYYYMMDDTHHMMSSZ.json）で、途中で消えた回や市場ごとの残りの銘柄の
推移を見るにはファイルを1つずつ開くしかなかった。ここでは読むだけで、回ごとに1行の表
（DataFrame）にする。本番のジョブ・最適化の順・飛ばし・知らせには効かない。

- 名前が YYYYMMDDTHHMMSSZ.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす
- 無い項目は空（None）にし、0 と分ける。backlog の市場が None（数えられなかった市場）なら
  その市場の remaining と oldest_optimized は空にする
- finished は finished_at が入っているか。途中で消えた回は False で、数の列は空になる
- 市場の列は jp・us を必ず置き、記録に他の市場があれば名前の順に足す
"""

import glob
import json
import os
import re
from datetime import datetime
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv, format_drift_check_markdown
from src.utils.logger import get_logger

logger = get_logger(__name__)

BASE_COLUMNS: list[str] = [
    "started_at",
    "finished_at",
    "finished",
    "duration_min",
    "n_targets",
    "success",
    "skipped",
    "failed",
    "n_error_symbols",
]

DEFAULT_MARKETS: tuple[str, ...] = ("jp", "us")

_NAME_PATTERN = re.compile(r"^(\d{8}T\d{6}Z)\.json$")


def read_optimize_run_files(record_dir: str) -> list[tuple[str, dict]]:
    """record_dir の YYYYMMDDTHHMMSSZ.json を開始の順に読み、(名前の時刻, 中身) を返す。"""
    records: list[tuple[str, dict]] = []
    for path in sorted(glob.glob(os.path.join(record_dir, "*.json"))):
        match = _NAME_PATTERN.match(os.path.basename(path))
        if match is None:
            logger.warning("週の最適化の回の記録の名前の形が違うため飛ばす: %s", path)
            continue
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            logger.warning("週の最適化の回の記録を読めず飛ばす: %s (%s)", path, e)
            continue
        if not isinstance(data, dict):
            logger.warning("週の最適化の回の記録の形が違うため飛ばす: %s", path)
            continue
        records.append((match.group(1), data))
    return sorted(records, key=lambda r: r[0])


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _parse_time(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _duration_min(started: str | None, finished: str | None) -> float | None:
    start, end = _parse_time(started), _parse_time(finished)
    if start is None or end is None:
        return None
    try:
        return (end - start).total_seconds() / 60.0
    except TypeError:
        # 片方だけ時差の無い時刻のとき
        return None


def _backlog(data: dict) -> dict[str, Any]:
    backlog = data.get("backlog")
    return {str(m): v for m, v in backlog.items()} if isinstance(backlog, dict) else {}


def _n_error_symbols(data: dict) -> int | None:
    by_market = data.get("by_market")
    if not isinstance(by_market, dict):
        return None
    total = 0
    for counts in by_market.values():
        symbols = counts.get("error_symbols") if isinstance(counts, dict) else None
        if isinstance(symbols, list):
            total += len(symbols)
    return total


def market_columns(markets: list[str]) -> list[str]:
    """市場ごとの列の名前（remaining_<market>・oldest_optimized_<market> の順）。"""
    columns: list[str] = []
    for market in markets:
        columns += [f"remaining_{market}", f"oldest_optimized_{market}"]
    return columns


def _markets(records: list[tuple[str, dict]]) -> list[str]:
    extra: set[str] = set()
    for _, data in records:
        extra |= set(_backlog(data).keys())
    return list(DEFAULT_MARKETS) + sorted(extra - set(DEFAULT_MARKETS))


def build_optimize_run_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(名前の時刻, 中身) の並びから、開始の順に1回1行の表を作る。"""
    markets = _markets(records)
    columns = BASE_COLUMNS + market_columns(markets)
    rows: list[dict] = []
    for _, data in sorted(records, key=lambda r: r[0]):
        started = _text(data.get("started_at"))
        finished = _text(data.get("finished_at"))
        totals = data.get("totals")
        totals = totals if isinstance(totals, dict) else {}
        row: dict[str, Any] = {
            "started_at": started,
            "finished_at": finished,
            "finished": finished is not None,
            "duration_min": _duration_min(started, finished),
            "n_targets": _integer(data.get("n_targets")),
            "success": _integer(totals.get("success")),
            "skipped": _integer(totals.get("skipped")),
            "failed": _integer(totals.get("failed")),
            "n_error_symbols": _n_error_symbols(data),
        }
        backlog = _backlog(data)
        for market in markets:
            entry = backlog.get(market)
            entry = entry if isinstance(entry, dict) else {}
            row[f"remaining_{market}"] = _integer(entry.get("remaining"))
            row[f"oldest_optimized_{market}"] = _text(entry.get("oldest_optimized"))
        rows.append(row)
    df = pd.DataFrame(rows, columns=columns)
    # 空が混じっても 16.0 でなく 16 と出るよう、欠けを持てる整数の列にする
    int_columns = ["n_targets", "success", "skipped", "failed", "n_error_symbols"]
    int_columns += [f"remaining_{m}" for m in markets]
    df = df.astype(dict.fromkeys(int_columns, "Int64"))
    df["finished"] = df["finished"].astype("boolean")
    df["duration_min"] = df["duration_min"].astype("float64")
    return df


def load_optimize_run_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、回ごとの表を返す。"""
    return build_optimize_run_trend(read_optimize_run_files(record_dir))


def format_optimize_run_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_optimize_run_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
