"""月報の「引け前の評価」の節（#3437）。

15:00 の引け前の評価の記録（results/pre_close_alerts の <JST の日付>.json、1日1回）は
月報に出ず、月に何回、損切り・利確の推奨が出て、予想なしの保有が何回あったかを月の単位で
読めなかった。日付が対象の月に入る記録を数え、1行の表にする。読むのは
reporting/pre_close_alerts_trend.py の load_pre_close_alerts_trend で、値は変えない。
評価しなかった日（n_positions が欠け）は「評価しなかった日数」に数え、型ごとの延べ数には
数えない。stop_loss の銘柄は出た順に重ねずに並べる。monthly_report_trend.py は知らない節を
読み飛ばすので、月報の読み返しの値は変わらない。
"""

from __future__ import annotations

import pandas as pd

from src.reporting.pre_close_alerts_trend import COUNT_COLUMNS, load_pre_close_alerts_trend

PRE_CLOSE_SECTION = "## 引け前の評価"
_NO_DATA = "引け前の評価の記録データなし"
_NO_SYMBOLS = "なし"
_HEADER = (
    "| 評価した日数 | 評価しなかった日数 | take_profit | stop_loss | hold | no_prediction "
    "| stop_loss の銘柄 |"
)
_SEPARATOR = "|---|---|---|---|---|---|---|"


def _stop_loss_symbols(df: pd.DataFrame) -> str:
    """月の stop_loss の銘柄を、出た順に重ねずに空白で並べる（無ければ「なし」）。"""
    symbols: list[str] = []
    for text in df["stop_loss_symbols"].dropna():
        for symbol in str(text).split():
            if symbol not in symbols:
                symbols.append(symbol)
    return " ".join(symbols) if symbols else _NO_SYMBOLS


def pre_close_lines(record_dir: str, target_month: str) -> list[str]:
    """日付が target_month（YYYY-MM）に入る引け前の評価の記録を数え、節の行を返す。"""
    lines = [PRE_CLOSE_SECTION, ""]
    df = load_pre_close_alerts_trend(record_dir)
    if not df.empty:
        df = df[df["date"].astype(str).str.startswith(f"{target_month}-")]
    if df.empty:
        return lines + [_NO_DATA, ""]
    skipped = int(df["n_positions"].isna().sum())
    evaluated = len(df) - skipped
    sums = " | ".join(str(int(df[column].sum(skipna=True))) for column in COUNT_COLUMNS)
    row = f"| {evaluated} | {skipped} | {sums} | {_stop_loss_symbols(df)} |"
    return lines + [_HEADER, _SEPARATOR, row, ""]
