"""月報の「市場別の的中率と基準」の節（#1816）。

全体の Hit Rate 1つでは、片方の市場が多数派の基準（常に多い方の向きを言った場合の的中率）
より下でも隠れる。読み込み済みの窓の採点を市場ごとに分け、基準の物差し（#1309 の
baseline_metrics）で件数・的中率・多数派の基準・差・rank_corr・予想の上げ率（#2381）を出す。
窓に challenger の行があるときだけ、その後ろに同じ物差しの challenger の節を足す（#2617）。

reporting は prediction を import できない（BC の独立）。物差しの関数は合成ルートが渡す。
"""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Optional

import pandas as pd

from src.reporting.kpi import _REPORT_DAYS, predicted_jst_date, window_start_jst
from src.reporting.monthly_format import _f2, _pct, _pt
from src.utils.japan_time import isoformat_utc, to_utc

BaselineFn = Callable[[pd.DataFrame], dict]

_TABLE_HEADER = "| 市場 | 件数 | 的中率 | 多数派の基準 | 差 | rank_corr | 予想の上げ率 |"
_TABLE_RULE = "|---|---|---|---|---|---|---|"


def _in_window(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """predicted_at の JST の日付が窓の中の行に絞る。"""
    if "predicted_at" in df.columns:
        df = df[predicted_jst_date(df["predicted_at"]) >= window_start_jst(days)]
    return df


def _window_rows(accuracy_df: pd.DataFrame, days: int) -> pd.DataFrame:
    """月報の Hit Rate と同じ行（production・predicted_at の JST の日付が窓の中）に絞る。"""
    df = accuracy_df
    if "model_name" in df.columns:
        df = df[df["model_name"] == "production"]
    return _in_window(df, days)


def _after(df: pd.DataFrame, since: datetime) -> pd.DataFrame:
    """predicted_at（UTC の 'YYYYMMDD_HHMMSS'）が since より後の行に絞る。読めない行は落とす。"""
    if "predicted_at" not in df.columns:
        return df.iloc[0:0]
    digits = df["predicted_at"].astype(str).str.replace(r"[^0-9]", "", regex=True)
    utc = pd.to_datetime(digits.str[:14], format="%Y%m%d%H%M%S", errors="coerce", utc=True)
    return df[(utc > pd.Timestamp(to_utc(since))).fillna(False).astype(bool)]


def _challenger_window_rows(
    accuracy_df: pd.DataFrame, days: int, since: Optional[datetime] = None
) -> pd.DataFrame:
    """窓の中の challenger の行に絞る（#2617）。model_name の列が無ければ空。

    since（今の challenger の版の境）があれば、その後に予想した行だけにする（#3433）。
    """
    if "model_name" not in accuracy_df.columns:
        return accuracy_df.iloc[0:0]
    df = _in_window(accuracy_df[accuracy_df["model_name"] == "challenger"], days)
    return df if since is None else _after(df, since)


def _market_rows(df: pd.DataFrame, baseline_fn: BaselineFn) -> list[str]:
    rows = []
    for market, group in df.groupby("market", sort=True):
        metrics = baseline_fn(group)
        if metrics.get("n_baseline", 0) > 0:
            rows.append(_market_row(str(market), metrics))
    return rows


def _market_row(market: str, metrics: dict) -> str:
    majority = metrics.get("majority_baseline_accuracy")
    diff = metrics.get("hit_rate_minus_majority")
    hit = majority + diff if majority is not None and diff is not None else None
    return (
        f"| {market} | {metrics.get('n_baseline', 0)} | {_pct(hit)} | {_pct(majority)} "
        f"| {_pt(diff)} | {_f2(metrics.get('rank_corr'))} "
        f"| {_pct(metrics.get('predicted_up_rate'))} |"
    )


def market_baseline_lines(
    accuracy_df: Optional[pd.DataFrame],
    baseline_fn: Optional[BaselineFn],
    days: int = _REPORT_DAYS,
    challenger_since: Optional[datetime] = None,
) -> list[str]:
    """節の Markdown の行を返す。

    的中率は baseline_fn と同じ行（予想と実際の変化率がそろった行）での向きの的中率で、
    多数派の基準との差は baseline_fn の hit_rate_minus_majority をそのまま出す。
    challenger_since は今の challenger の版の境（UTC）。challenger の節だけをこれより後の
    行で数える。None なら版で切らない（#3433）。
    """
    lines = [f"## 市場別の的中率と基準（直近{days}日）", ""]
    if baseline_fn is None:
        return lines + ["基準の物差しが渡されていないため出さない", ""]
    if accuracy_df is None or accuracy_df.empty or "market" not in accuracy_df.columns:
        return lines + ["採点データなし", ""]
    rows = _market_rows(_window_rows(accuracy_df, days), baseline_fn)
    if not rows:
        lines += ["採点データなし", ""]
    else:
        lines += [
            _TABLE_HEADER,
            _TABLE_RULE,
            *rows,
            "",
            "多数派の基準は、窓の中で常に多い方の向きを言った場合の的中率。差が負の市場は基準に負けている。",
            "予想の上げ率が 100% に近い市場は、的中率が実際の上げ率と同じになる。",
            "",
        ]
    return lines + _challenger_lines(accuracy_df, baseline_fn, days, challenger_since)


def _challenger_note(since: Optional[datetime]) -> str:
    if since is None:
        return "版の境が分からないため、窓の中の challenger の行を版で切らずに数えた。"
    return f"今の challenger の版（{isoformat_utc(since)} に学んだ版）の行だけで数えた値。"


def _challenger_lines(
    accuracy_df: pd.DataFrame,
    baseline_fn: BaselineFn,
    days: int,
    since: Optional[datetime] = None,
) -> list[str]:
    """窓に challenger の行があるときだけ、同じ物差しで市場ごとの節を返す（#2617）。

    見出しは「## 市場別の的中率と基準」で始めない（月報の推移の前方一致で production の行と
    混ざらないため）。
    """
    rows = _market_rows(_challenger_window_rows(accuracy_df, days, since), baseline_fn)
    if not rows:
        return []
    return [
        f"## challenger の市場別の的中率と基準（直近{days}日）",
        "",
        _TABLE_HEADER,
        _TABLE_RULE,
        *rows,
        "",
        "challenger の影の予想を、production と同じ多数派の基準で市場ごとに数えた値。",
        _challenger_note(since),
        "",
    ]
