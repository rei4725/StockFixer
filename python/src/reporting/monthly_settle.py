"""月報の「紙の約定の行き先」の節（#3479）。

紙の約定の回の記録（results/settle の YYYY-MM-DD_HHMMSS_ffffff.json、9:05 とやり直しの回）は
月報に出ず、月に何件の注文が約定・失効・断りで終わったかを月の単位で読めなかった。
回ごとの counts を足すと、据え置き（held_*）の後に約定した注文を重ねて数えるので、
reporting/settle_order_days.py の load_settle_order_days の注文ごとの表を使い、
最初に載った回の時刻（first_run_at_jst）の先頭10文字が対象の月に入る注文を、
最後の行き先（last_outcome）ごとに数える。読むだけで、約定・DB・記録の書き方には効かない。

- first_run_at_jst が欠けた注文は数えない
- last_outcome が欠けた注文は null の行に数える
- 行の並びは注文数の多い順、同じ数なら行き先の名前の順
- monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない
"""

from __future__ import annotations

from src.reporting.settle_order_days import load_settle_order_days

SETTLE_SECTION = "## 紙の約定の行き先"
_NO_DATA = "データなし"
_HEADER = "| last_outcome | 注文数 |"
_SEPARATOR = "|---|---|"
_NULL = "null"


def settle_lines(record_dir: str, target_month: str) -> list[str]:
    """最初の回が target_month（YYYY-MM）に入る注文を最後の行き先ごとに数え、節の行を返す。"""
    lines = [SETTLE_SECTION, ""]
    df = load_settle_order_days(record_dir)
    if not df.empty:
        first = df["first_run_at_jst"]
        in_month = first.notna() & first.astype(str).str[:10].str.startswith(f"{target_month}-")
        df = df[in_month]
    if df.empty:
        return lines + [_NO_DATA, ""]

    counts: dict[str, int] = {}
    for outcome in df["last_outcome"]:
        key = outcome if isinstance(outcome, str) else _NULL
        counts[key] = counts.get(key, 0) + 1
    rows = [
        f"| {outcome} | {count} |"
        for outcome, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    held = int((df["held_runs"] >= 1).sum())
    summary = f"月の注文数: {len(df)}（据え置きを経た注文: {held}）"
    return lines + [_HEADER, _SEPARATOR, *rows, "", summary, ""]
