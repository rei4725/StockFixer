"""月報の「影の比べの週」の節（#2773）。

週ごとの影の比べ（results/accuracy/shadow の YYYY-Www.json）は月報に出ず、challenger が
月に何週勝てず、ゲートを何の理由で飛ばしたかを月の単位で読めなかった。週の月曜が対象の月に
入る週を1行ずつ書き、表の下に月の週数・challenger が勝った週の数・昇格した週の数を書く。
比べていない週（shadow_trend.is_unmeasured）があれば、月の週数の後ろに括弧で別に書く（#3500）。
窓が短く判定を据え置いた週の勝ちは、勝った週に数えず比べていない週に入れる（#3540）。
読むのは reporting/shadow_trend.py の load_shadow_trend で、値は変えない。
monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない。
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Optional

from src.reporting.monthly_format import _pct, _pt, _value
from src.reporting.shadow_trend import is_short_window, is_unmeasured, load_shadow_trend

SHADOW_WEEKS_SECTION = "## 影の比べの週"
_NO_DATA = "影の比べの週データなし"
_HEADER = (
    "| 週 | production 的中率 | challenger 的中率 | 差 | production 順位相関 "
    "| challenger 順位相関 | challenger 勝ち | 飛ばした理由 | 昇格 |"
)


def _week_monday(week: str) -> Optional[date]:
    """'YYYY-Www' を、その週の月曜に直す（読めなければ None）。"""
    try:
        year, number = week.split("-W")
        return date.fromisocalendar(int(year), int(number), 1)
    except ValueError:
        return None


def _corr(value: Any) -> str:
    number = _value(value)
    return "N/A" if number is None else f"{number:.3f}"


def _flag(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return "N/A"


def _text(value: Any) -> str:
    """文字の欄は、欄の無い週が None か NaN になるので、どちらも N/A にする。"""
    if value is None or (isinstance(value, float) and math.isnan(value)) or value == "":
        return "N/A"
    return str(value)


def _in_month(week: Any, target_month: str) -> bool:
    monday = _week_monday(str(week))
    return monday is not None and monday.strftime("%Y-%m") == target_month


def shadow_weeks_lines(shadow_dir: str, target_month: str) -> list[str]:
    """週の月曜が target_month（YYYY-MM）に入る週の、影の比べの行を返す。"""
    lines = [SHADOW_WEEKS_SECTION, ""]
    df = load_shadow_trend(shadow_dir)
    if not df.empty:
        df = df[[_in_month(week, target_month) for week in df["week"]]]
    if df.empty:
        return lines + [_NO_DATA, ""]
    rows = [
        f"| {r.week} | {_pct(_value(r.production_hit_rate))} "
        f"| {_pct(_value(r.challenger_hit_rate))} | {_pt(_value(r.hit_rate_diff))} "
        f"| {_corr(r.production_daily_rank_corr)} | {_corr(r.challenger_daily_rank_corr)} "
        f"| {_flag(r.challenger_wins)} | {_text(r.gate_skipped_reason)} "
        f"| {_flag(r.promoted)} |"
        for r in df.itertuples(index=False)
    ]
    records = df.to_dict("records")
    # 窓が短く判定を据え置いた週の勝ちは偶然でありうるので、勝った週に数えない（#3540）
    wins = sum(1 for row in records if row["challenger_wins"] is True and not is_short_window(row))
    promoted = sum(1 for value in df["promoted"] if value is True)
    # 比べていない週は勝てなかった週と見分けがつかないので、月の週数と別に出す（#3500）
    unmeasured = sum(1 for row in records if is_unmeasured(row))
    weeks = f"{len(df)}（比べていない週: {unmeasured}）" if unmeasured else f"{len(df)}"
    count_line = f"月の週数: {weeks}、challenger が勝った週: {wins}、昇格した週: {promoted}"
    return lines + [
        _HEADER,
        "|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        count_line,
        "",
    ]
