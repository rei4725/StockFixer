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
- memory_peak（#2893）から RSS・cgroup の最大と上限を MiB で、最大と上限の比、測った数、
  最後の時刻を読む（#2964）。memory_peak が無い・null の回と数でない値は 0 でなく空にする。
  比は上限が空か 0 なら空にする
"""

import re
from datetime import datetime
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv, format_drift_check_markdown
from src.reporting.json_reports import (
    exact_int_or_none,
    finite_number,
    int_or_none,
    read_named_json_files,
    text_or_none,
)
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
    "rss_peak_mib",
    "cgroup_peak_mib",
    "cgroup_max_mib",
    "cgroup_peak_ratio",
    "memory_samples",
    "last_sampled_at",
]

_BYTES_PER_MIB = 1024 * 1024

DEFAULT_MARKETS: tuple[str, ...] = ("jp", "us")

_NAME_PATTERN = re.compile(r"^(\d{8}T\d{6}Z)\.json$")


def read_optimize_run_files(record_dir: str) -> list[tuple[str, dict]]:
    """record_dir の YYYYMMDDTHHMMSSZ.json を開始の順に読み、(名前の時刻, 中身) を返す。"""
    return sorted(
        read_named_json_files(record_dir, _NAME_PATTERN, "週の最適化の回の記録", logger),
        key=lambda r: r[0],
    )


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


def _mib(value: Any) -> float | None:
    number = finite_number(value)
    return None if number is None else number / _BYTES_PER_MIB


def _memory_peak(data: dict) -> dict[str, Any]:
    """memory_peak（#2893）を MiB・比・測った数・最後の時刻の列にする（無ければ空）。"""
    peak = data.get("memory_peak")
    peak = peak if isinstance(peak, dict) else {}
    current = finite_number(peak.get("cgroup_current_bytes"))
    limit = finite_number(peak.get("cgroup_max_bytes"))
    ratio = current / limit if current is not None and limit else None
    return {
        "rss_peak_mib": _mib(peak.get("rss_bytes")),
        "cgroup_peak_mib": _mib(current),
        "cgroup_max_mib": _mib(limit),
        "cgroup_peak_ratio": ratio,
        "memory_samples": exact_int_or_none(peak.get("samples")),
        "last_sampled_at": text_or_none(peak.get("last_sampled_at")),
    }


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
        started = text_or_none(data.get("started_at"))
        finished = text_or_none(data.get("finished_at"))
        totals = data.get("totals")
        totals = totals if isinstance(totals, dict) else {}
        row: dict[str, Any] = {
            "started_at": started,
            "finished_at": finished,
            "finished": finished is not None,
            "duration_min": _duration_min(started, finished),
            "n_targets": int_or_none(data.get("n_targets")),
            "success": int_or_none(totals.get("success")),
            "skipped": int_or_none(totals.get("skipped")),
            "failed": int_or_none(totals.get("failed")),
            "n_error_symbols": _n_error_symbols(data),
        }
        row.update(_memory_peak(data))
        backlog = _backlog(data)
        for market in markets:
            entry = backlog.get(market)
            entry = entry if isinstance(entry, dict) else {}
            row[f"remaining_{market}"] = int_or_none(entry.get("remaining"))
            row[f"oldest_optimized_{market}"] = text_or_none(entry.get("oldest_optimized"))
        rows.append(row)
    df = pd.DataFrame(rows, columns=columns)
    # 空が混じっても 16.0 でなく 16 と出るよう、欠けを持てる整数の列にする
    int_columns = ["n_targets", "success", "skipped", "failed", "n_error_symbols"]
    int_columns += ["memory_samples"]
    int_columns += [f"remaining_{m}" for m in markets]
    df = df.astype(dict.fromkeys(int_columns, "Int64"))
    df["finished"] = df["finished"].astype("boolean")
    float_columns = ["duration_min", "rss_peak_mib", "cgroup_peak_mib", "cgroup_max_mib"]
    float_columns += ["cgroup_peak_ratio"]
    df = df.astype(dict.fromkeys(float_columns, "float64"))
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
