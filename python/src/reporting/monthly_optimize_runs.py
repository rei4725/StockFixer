"""月報の「週の最適化の回」の節（#3633）。

週の最適化の回の記録（results/optimize_runs の YYYYMMDDTHHMMSSZ.json、
orchestration/jobs/optimize_run_record.py）は手で流す optimize_run_trend.py でしか読み返せず、
その月に何回始まり、何回終わらずに消え、メモリの最大がどうだったかが月報から読めなかった。
ここでは読むだけで、optimize_run_trend.py の load_optimize_run_trend で読んだ表から、
開始の時刻（started_at）を JST に直した日付が対象の月に入る回だけを使う。

- JST の日付ごとに1行: 始まった回・終わった回・途中で消えた回の数、終わった回の success と
  failed の合計、cgroup_peak_ratio の最大、その日の最後に始まった回の remaining_jp・remaining_us
- 表の下に月の合計の1行（始まった回・終わった回・途中で消えた回）
- 欠けた値は合計と最大から外す（全部欠けなら null）。started_at の読めない回は日付が決まらないので
  使わない。記録が無い月は「データなし」
- monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.reporting.markdown_table import format_markdown_table, null_cell
from src.reporting.optimize_run_trend import load_optimize_run_trend

OPTIMIZE_RUN_SECTION = "## 週の最適化の回"
_NO_DATA = "データなし"
_JST = "Asia/Tokyo"
_COLUMNS: list[str] = [
    "date_jst",
    "started",
    "finished",
    "unfinished",
    "success",
    "failed",
    "cgroup_peak_ratio_max",
    "remaining_jp",
    "remaining_us",
]


def _int_total(values: pd.Series) -> int | None:
    """欠けを外した合計（全部欠けなら None）。"""
    present = values.dropna()
    return int(present.sum()) if len(present) else None


def _float_max(values: pd.Series) -> float | None:
    present = values.dropna()
    return float(present.max()) if len(present) else None


def _int_or_none(value: Any) -> int | None:
    return None if pd.isna(value) else int(value)


def _day_row(date_jst: str, group: pd.DataFrame) -> dict[str, Any]:
    finished = group[group["finished"].fillna(False).astype(bool)]
    last = group.sort_values("started_jst").iloc[-1]
    return {
        "date_jst": date_jst,
        "started": len(group),
        "finished": len(finished),
        "unfinished": len(group) - len(finished),
        "success": _int_total(finished["success"]),
        "failed": _int_total(finished["failed"]),
        "cgroup_peak_ratio_max": _float_max(group["cgroup_peak_ratio"]),
        "remaining_jp": _int_or_none(last["remaining_jp"]),
        "remaining_us": _int_or_none(last["remaining_us"]),
    }


def _month_runs(record_dir: str, target_month: str) -> pd.DataFrame:
    df = load_optimize_run_trend(record_dir)
    started = pd.to_datetime(df["started_at"], utc=True, errors="coerce", format="ISO8601")
    df = df.assign(started_jst=started.dt.tz_convert(_JST))
    df = df[df["started_jst"].notna()]
    df = df.assign(date_jst=df["started_jst"].dt.strftime("%Y-%m-%d"))
    return df[df["date_jst"].str.startswith(f"{target_month}-")]


def optimize_run_lines(record_dir: str, target_month: str) -> list[str]:
    """開始が JST で target_month（YYYY-MM）に入る週の最適化の回を読み、節の行を返す。"""
    lines = [OPTIMIZE_RUN_SECTION, ""]
    df = _month_runs(record_dir, target_month)
    if df.empty:
        return lines + [_NO_DATA, ""]
    rows = [_day_row(str(date), group) for date, group in df.groupby("date_jst", sort=True)]
    table = pd.DataFrame(rows, columns=_COLUMNS, dtype=object)
    started = int(table["started"].sum())
    finished = int(table["finished"].sum())
    total = (
        f"月の合計: 始まった回 {started}、終わった回 {finished}、"
        f"途中で消えた回 {started - finished}"
    )
    return lines + format_markdown_table(table, null_cell).split("\n") + ["", total, ""]
