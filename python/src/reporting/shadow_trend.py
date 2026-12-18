"""results/accuracy/shadow の週ごとの影の比べの JSON を読み返し、週ごとの1行の表を作る（#1863）。

書く側（prediction/shadow_record.py）の JSON は1週1ファイルで、challenger が勝たない週や
定数の予想で比べを飛ばした週が何週続いたかを見るには、ファイルを1つずつ開くしかなかった。
ここでは読むだけで、本番のジョブには組み込まない。

- 列は記録の欄に、challenger と production の的中率の差（hit_rate_diff）と、
  challenger_wins が false の週・challenger_constant が true の週の続いた数を足す
- 右端に、影の比べとゲートの成否・今週の challenger の数・shadow_error の頭・
  勝ちの決め方（daily_rank_corr と win_rule）の列を足す（#2061）
- その後ろに、challenger の学習の時刻・production の替わった時刻・ゲートの判定（eligible）と
  理由（記録の reason の頭）の列を足す（#2335）
- その後ろに、production と challenger の順位相関の t と日数の列を足す（#2704）。
  取引日（記録の <role>_daily_rank_corr_n_trading_days、無ければ window_days）が5日より少ない週の
  t は空にする。市場ごとの表も、市場の取引日の数（無ければ市場の日数と window_days の小さい方）で
  同じように空にする（#3510 の前に書かれた t、#3622）
- 欄の無い古い週はその列を空にする。続いた数は、その欄の値が条件に合う週だけを数え、
  合わない週で 0 に戻る
- 比べていない週（challenger_wins が欠け・shadow_failed が真・window_days が 0・
  gate_skipped_reason が window_too_short で始まる、#3540）は、
  2つの続いた数の列を欠け（pd.NA）にし、数を 0 に戻さず加えもせずに次の週へ持ち越す
  （promotion_gate_trend._add_fail_streaks と同じ形、#2822）
- 読めないファイル・形の違う JSON は警告を出して飛ばす
"""

import math
from collections.abc import Mapping
from typing import Any, Optional

import pandas as pd

from src.domain.rank_corr_t_window import readable_rank_corr_t
from src.reporting.json_reports import (
    bool_or_none,
    finite_number,
    read_json_reports,
    text_or_none,
)
from src.reporting.markdown_table import format_markdown_table
from src.utils.logger import get_logger

logger = get_logger(__name__)

NUMBER_COLUMNS: tuple[str, ...] = (
    "window_days",
    "production_hit_rate",
    "challenger_hit_rate",
    "production_sharpe",
    "challenger_sharpe",
    "n_production",
    "n_challenger",
    "challenger_prediction_std",
    "retry_count",
)
FLAG_COLUMNS: tuple[str, ...] = ("challenger_wins", "challenger_constant", "promoted")
TEXT_COLUMNS: tuple[str, ...] = ("written_at", "gate_skipped_reason")
DIFF_COLUMN = "hit_rate_diff"
NOT_WIN_STREAK = "challenger_not_win_streak"
CONSTANT_STREAK = "challenger_constant_streak"
SHADOW_COLUMNS: list[str] = [
    "week",
    "written_at",
    "window_days",
    "production_hit_rate",
    "challenger_hit_rate",
    DIFF_COLUMN,
    "production_sharpe",
    "challenger_sharpe",
    "n_production",
    "n_challenger",
    "challenger_wins",
    NOT_WIN_STREAK,
    "challenger_prediction_std",
    "challenger_constant",
    CONSTANT_STREAK,
    "gate_skipped_reason",
    "promoted",
    "retry_count",
]

# 影の比べとゲートの成否・今週の challenger の数・失敗の文の頭・勝ちの決め方（#2061）。
# 今の列の並びを変えないよう、右端に足す
STATUS_FLAG_COLUMNS: tuple[str, ...] = (
    "shadow_evaluated",
    "shadow_failed",
    "gate_evaluated",
    "gate_failed",
)
FRESH_COUNT = "fresh_challenger_count"
SHADOW_ERROR = "shadow_error"
SHADOW_ERROR_HEAD = 120
RANK_NUMBER_COLUMNS: tuple[str, ...] = (
    "production_daily_rank_corr",
    "challenger_daily_rank_corr",
)
WIN_RULE = "win_rule"
SHADOW_COLUMNS += [
    *STATUS_FLAG_COLUMNS,
    FRESH_COUNT,
    SHADOW_ERROR,
    *RANK_NUMBER_COLUMNS,
    WIN_RULE,
]

# production の替わった時刻・challenger の学習の時刻・ゲートの判定と理由（#2335）。
# 今の列の並びを変えないよう、#2061 の列の後ろに足す
GATE_TEXT_COLUMNS: tuple[str, ...] = ("challenger_trained_at", "production_changed_at")
ELIGIBLE = "eligible"
GATE_REASON = "gate_reason"
SHADOW_COLUMNS += [*GATE_TEXT_COLUMNS, ELIGIBLE, GATE_REASON]

# 順位相関の日ごとの値の t と日数（#2704）。鍵は #2519 の後の週の記録にだけある。
# 今の列の並びを変えないよう、#2335 の列の後ろに足す。市場ごとの欄は入れ子なので列にせず、
# build_shadow_rank_corr_by_market の別の表にする（#3326）
RANK_T_COLUMNS: tuple[str, ...] = (
    "production_daily_rank_corr_t",
    "production_daily_rank_corr_n_days",
    "challenger_daily_rank_corr_t",
    "challenger_daily_rank_corr_n_days",
)
SHADOW_COLUMNS += [*RANK_T_COLUMNS]


def load_shadow_records(shadow_dir: str) -> list[dict]:
    """shadow_dir の YYYY-Www.json を週の順に読む（読めないものは飛ばす）。"""
    return read_json_reports(shadow_dir, "*.json", "week", "影の比べの JSON", logger)


def _row(record: dict) -> dict:
    row: dict[str, Any] = {"week": str(record.get("week", ""))}
    for column in NUMBER_COLUMNS:
        row[column] = finite_number(record.get(column))
    for column in FLAG_COLUMNS:
        row[column] = bool_or_none(record.get(column))
    for column in TEXT_COLUMNS:
        row[column] = text_or_none(record.get(column))
    production = row["production_hit_rate"]
    challenger = row["challenger_hit_rate"]
    row[DIFF_COLUMN] = None if production is None or challenger is None else challenger - production
    for column in STATUS_FLAG_COLUMNS:
        row[column] = bool_or_none(record.get(column))
    fresh = record.get("fresh_challengers")
    row[FRESH_COUNT] = float(len(fresh)) if isinstance(fresh, list) else None
    error = text_or_none(record.get(SHADOW_ERROR))
    row[SHADOW_ERROR] = None if error is None else error[:SHADOW_ERROR_HEAD]
    for column in RANK_NUMBER_COLUMNS:
        row[column] = finite_number(record.get(column))
    row[WIN_RULE] = text_or_none(record.get(WIN_RULE))
    for column in GATE_TEXT_COLUMNS:
        row[column] = text_or_none(record.get(column))
    row[ELIGIBLE] = bool_or_none(record.get(ELIGIBLE))
    reason = text_or_none(record.get("reason"))
    row[GATE_REASON] = None if reason is None else reason[:SHADOW_ERROR_HEAD]
    for column in RANK_T_COLUMNS:
        row[column] = finite_number(record.get(column))
    window_days = row["window_days"]
    for role in RANK_CORR_ROLES:
        # 取引日が線に届かない週の t（#3510 の前に書かれた値）は空にする（#3622）
        n_trading = finite_number(record.get(f"{role}_daily_rank_corr_n_trading_days"))
        days = n_trading if n_trading is not None else window_days
        column = f"{role}_daily_rank_corr_t"
        row[column] = readable_rank_corr_t(row[column], days)
    return row


SHORT_WINDOW_PREFIX = "window_too_short"


def is_short_window(row: Mapping[str, Any]) -> bool:
    """窓が短く、勝ちでも昇格の判定を据え置いた週か（gate_skipped_reason の頭）を返す（#3540）。

    書く側（weekly_training._short_window_reason、#2929）は challenger が勝った週にだけ書く。
    """
    reason = row.get("gate_skipped_reason")
    return isinstance(reason, str) and reason.startswith(SHORT_WINDOW_PREFIX)


def is_unmeasured(row: Mapping[str, Any]) -> bool:
    """比べていない週か（challenger_wins が欠け・影の比べが落ちた・窓が0日）を返す（#2822）。

    窓が短く判定を据え置いた週（is_short_window）も、偶然の勝ちとして比べていない週にする（#3540）。
    月報の影の比べの節（monthly_shadow_weeks.py）も、この1か所で数える（#3500）。
    """
    return (
        row["challenger_wins"] is None
        or row["shadow_failed"] is True
        or row["window_days"] == 0
        or is_short_window(row)
    )


def _streaks(flags: list[bool | None], measured: list[bool], target: bool) -> list[Any]:
    """flags が target と同じ値の週が、その週まで何週続いたかを返す。

    比べていない週は pd.NA にし、数は戻さず加えもせずに次の週へ持ち越す
    （promotion_gate_trend._add_fail_streaks と同じ形）。
    """
    out: list[Any] = []
    count = 0
    for flag, ok in zip(flags, measured):
        if not ok:
            out.append(pd.NA)
            continue
        count = count + 1 if flag is target else 0
        out.append(count)
    return out


def build_shadow_trend(records: list[dict]) -> pd.DataFrame:
    """週ごとの1行の表を週の順に返す（列は SHADOW_COLUMNS）。"""
    rows = sorted((_row(r) for r in records), key=lambda r: r["week"])
    wins = [r["challenger_wins"] for r in rows]
    constants = [r["challenger_constant"] for r in rows]
    measured = [not is_unmeasured(r) for r in rows]
    not_wins = _streaks(wins, measured, False)
    constant_streaks = _streaks(constants, measured, True)
    for row, not_win, constant in zip(rows, not_wins, constant_streaks):
        row[NOT_WIN_STREAK] = not_win
        row[CONSTANT_STREAK] = constant
    df = pd.DataFrame(rows, columns=SHADOW_COLUMNS)
    for column in [
        *NUMBER_COLUMNS,
        DIFF_COLUMN,
        FRESH_COUNT,
        *RANK_NUMBER_COLUMNS,
        *RANK_T_COLUMNS,
    ]:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    for column in (NOT_WIN_STREAK, CONSTANT_STREAK):
        df[column] = df[column].astype("Int64")
    for column in list(FLAG_COLUMNS) + list(TEXT_COLUMNS):
        df[column] = df[column].astype(object)
    # 文字の列は pandas が空を NaN にするため、足した列は空を None にそろえる
    for column in [
        *STATUS_FLAG_COLUMNS,
        SHADOW_ERROR,
        WIN_RULE,
        *GATE_TEXT_COLUMNS,
        ELIGIBLE,
        GATE_REASON,
    ]:
        values = df[column].astype(object)
        df[column] = values.where(values.notna(), None)
    return df.reset_index(drop=True)


def load_shadow_trend(shadow_dir: str) -> pd.DataFrame:
    """shadow_dir の JSON を読み、週ごとの表を返す。"""
    return build_shadow_trend(load_shadow_records(shadow_dir))


RANK_CORR_ROLES: tuple[str, ...] = ("production", "challenger")
RANK_CORR_BY_MARKET_METRICS: tuple[str, ...] = (
    "daily_rank_corr",
    "daily_rank_corr_t",
    "daily_rank_corr_n_days",
    "daily_rank_corr_n_trading_days",
)
RANK_CORR_BY_MARKET_COLUMNS: list[str] = ["week", "role", "market", *RANK_CORR_BY_MARKET_METRICS]


def _market_trading_days(values: dict, window_days: Optional[float]) -> Optional[float]:
    """市場の欄の取引日の数（#3622）。

    鍵の無い古い欄は、その市場の daily_rank_corr_n_days（1市場では取引日の数）と
    週の window_days のうち、分かるものの小さい方とみなす。どちらも無ければ None。
    """
    n_trading = finite_number(values.get("daily_rank_corr_n_trading_days"))
    if n_trading is not None:
        return n_trading
    candidates = (finite_number(values.get("daily_rank_corr_n_days")), window_days)
    known = [days for days in candidates if days is not None]
    return min(known) if known else None


def _rank_corr_by_market_rows(record: dict) -> list[dict]:
    week = str(record.get("week", ""))
    window_days = finite_number(record.get("window_days"))
    rows: list[dict] = []
    for role in RANK_CORR_ROLES:
        by_market = record.get(f"{role}_daily_rank_corr_by_market")
        # 鍵の無い古い週・dict でない値は行を作らない
        if not isinstance(by_market, dict):
            continue
        for market, values in sorted(by_market.items()):
            if not isinstance(values, dict):
                continue
            row: dict[str, Any] = {"week": week, "role": role, "market": str(market)}
            for metric in RANK_CORR_BY_MARKET_METRICS:
                row[metric] = finite_number(values.get(metric))
            days = _market_trading_days(values, window_days)
            row["daily_rank_corr_t"] = readable_rank_corr_t(row["daily_rank_corr_t"], days)
            rows.append(row)
    return rows


def build_shadow_rank_corr_by_market(records: list[dict]) -> pd.DataFrame:
    """週の記録の <role>_daily_rank_corr_by_market を、週・役・市場ごとの1行の表にする（#3326）。

    行は週の順、週の中は production・challenger の順、役の中は市場の名前の順。
    列は RANK_CORR_BY_MARKET_COLUMNS。鍵の無い週・dict でない値は行を作らず、
    市場の欄に無い値（取引日の数の無い古い週など）は空にする。週の表（SHADOW_COLUMNS）は変えない。
    """
    ordered = sorted(records, key=lambda r: str(r.get("week", "")))
    rows = [row for record in ordered for row in _rank_corr_by_market_rows(record)]
    df = pd.DataFrame(rows, columns=RANK_CORR_BY_MARKET_COLUMNS)
    for column in RANK_CORR_BY_MARKET_METRICS:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    return df.reset_index(drop=True)


def load_shadow_rank_corr_by_market(shadow_dir: str) -> pd.DataFrame:
    """shadow_dir の JSON を読み、市場ごとの順位相関の表を返す（#3326）。"""
    return build_shadow_rank_corr_by_market(load_shadow_records(shadow_dir))


def tail_weeks(df: pd.DataFrame, n_weeks: int) -> pd.DataFrame:
    """week の列の値で直近 n_weeks 週の行だけを残す（1週に複数の行がある表のため）。"""
    weeks = sorted(set(df["week"]))[-n_weeks:] if n_weeks > 0 else []
    return df[df["week"].isin(weeks)].reset_index(drop=True)


def _cell(value: Any) -> str:
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4g}"
    return str(value)


def format_shadow_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（行が無ければ「データなし」）。"""
    return format_markdown_table(df, _cell)
