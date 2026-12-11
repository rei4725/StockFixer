"""月報の「予想の向き」の節（#3063）。

production の予想の向きの記録（results/prediction_invariants、#2421）と Challenger の影の予想の
向きの記録（results/challenger_direction、#2505）は月報に出ず、全銘柄を同じ向きに言った日が
月に何日あったかを月の単位で読めなかった。日付が対象の月に入る記録を取り、モデル・市場ごとに
1行「記録の日数・上げの割合の平均・最小・最大・偏った日数」を出す。読むのは
prediction_invariants_trend.py と challenger_direction_trend.py の読み手で、値は変えない。

- 偏った日数は、challenger は biased_markets にその市場がある日。production は violation_ids に
  A-4 がある日で、記録に市場の区別が無いので、表の列は「-」にして表の下に1行で書く
- 上げの割合が欠けた（市場の記録が無い・total が 0）日は、その市場の行に数えない
- 記録が無いモデルは行を出さない。両方無ければ「データなし」
monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない。
"""

from __future__ import annotations

import pandas as pd

from src.reporting.challenger_direction_trend import load_challenger_direction_trend
from src.reporting.monthly_format import _pct
from src.reporting.prediction_invariants_trend import load_prediction_invariants_trend

DIRECTION_SECTION = "## 予想の向き"
_NO_DATA = "予想の向きの記録データなし"
_HEADER = "| モデル | 市場 | 記録の日数 | 上げの割合の平均 | 最小 | 最大 | 偏った日数 |"
_SEPARATOR = "|---|---|---|---|---|---|---|"
_SHARE_PREFIX = "up_share_"
_A4 = "A-4"


def _in_month(df: pd.DataFrame, target_month: str) -> pd.DataFrame:
    if df.empty:
        return df
    return df[df["date"].astype(str).str.startswith(f"{target_month}-")]


def _markets(df: pd.DataFrame) -> list[str]:
    return [c[len(_SHARE_PREFIX) :] for c in df.columns if c.startswith(_SHARE_PREFIX)]


def _has(cell: object, item: str) -> bool:
    """「,」でつないだ文字列 cell に item があるか（欠けは無いとする）。"""
    return isinstance(cell, str) and item in cell.split(",")


def _model_rows(model: str, df: pd.DataFrame, biased_column: str | None) -> list[str]:
    """モデル1つの、市場ごとの行。biased_column が None なら偏った日数は「-」。"""
    rows: list[str] = []
    for market in _markets(df):
        known = df[df[f"{_SHARE_PREFIX}{market}"].notna()]
        if known.empty:
            continue
        shares = known[f"{_SHARE_PREFIX}{market}"].astype(float)
        if biased_column is None:
            biased = "-"
        else:
            biased = str(int(known[biased_column].map(lambda c, m=market: _has(c, m)).sum()))
        rows.append(
            f"| {model} | {market} | {len(known)} | {_pct(float(shares.mean()))} "
            f"| {_pct(float(shares.min()))} | {_pct(float(shares.max()))} | {biased} |"
        )
    return rows


def direction_lines(production_dir: str, challenger_dir: str, target_month: str) -> list[str]:
    """日付が target_month（YYYY-MM）に入る予想の向きの記録を数え、節の行を返す。"""
    lines = [DIRECTION_SECTION, ""]
    production = _in_month(load_prediction_invariants_trend(production_dir), target_month)
    challenger = _in_month(load_challenger_direction_trend(challenger_dir), target_month)
    rows: list[str] = []
    if not production.empty:
        rows += _model_rows("production", production, None)
    if not challenger.empty:
        rows += _model_rows("challenger", challenger, "biased_markets")
    if production.empty and challenger.empty:
        return lines + [_NO_DATA, ""]
    if rows:
        lines += [_HEADER, _SEPARATOR, *rows, ""]
    if not production.empty:
        a4_days = int(production["violation_ids"].map(lambda c: _has(c, _A4)).sum())
        lines += [
            f"production の偏った日数（{_A4}、市場の区別なし）: {a4_days} / {len(production)} 日",
            "",
        ]
    return lines
