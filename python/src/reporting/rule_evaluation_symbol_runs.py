"""results/rule_evaluation の記録の飛ばした銘柄の名前を、銘柄ごとに1行の表にする（#3463）。

書く側（orchestration/jobs/rule_evaluation_record.py、#3253）は回ごとに、有効ルールなしで
行を消した銘柄（skipped_deleted_symbols）と売りだけで残した銘柄（skipped_kept_sell_only_symbols）
の名前を書くが、回ごとの表（rule_evaluation_trend.py）は名前を読まず、同じ銘柄が何週続けて
有効ルールを失ったかは読めなかった。ここでは読むだけで、種類・市場・銘柄ごとに、載った回の数・
最初の回・最後の回・直近から続けて載った回の数を1行にする。本番のジョブには効かない。

- 読み方は rule_evaluation_trend と同じ（YYYY-MM-DD_HHMMSS.json だけ、壊れたファイルは警告で飛ばす）
- 名前の鍵が無い記録（#3253 の前の古い形）と、値がリストでない記録は、その種類の回の数に数えない。
  その種類の鍵があった回の数を市場ごとに recorded_runs に出し、「載らなかった」と「記録が無い」を分ける
- 直近から続けた回の数（latest_streak）は、その種類・市場で鍵があった回を新しい方からたどり、
  その銘柄が載らなかった回で止める。最後に鍵があった回に載っていなければ 0
- 同じ回に同じ銘柄が2度載っても1回と数える。市場の無い記録と、名前が文字でない項目は飛ばす
"""

import pandas as pd

from src.reporting.markdown_table import format_markdown_table, null_str_cell
from src.reporting.rule_evaluation_trend import read_rule_evaluation_files

# (種類の名前, 記録の鍵)。表の並びもこの順にする
SYMBOL_LISTS: tuple[tuple[str, str], ...] = (
    ("deleted", "skipped_deleted_symbols"),
    ("kept_sell_only", "skipped_kept_sell_only_symbols"),
)

SYMBOL_RUNS_COLUMNS: list[str] = [
    "kind",
    "market",
    "symbol",
    "runs",
    "first_run",
    "last_run",
    "latest_streak",
    "recorded_runs",
]


def _symbols(entries: list) -> set[str]:
    """名前の一覧から銘柄の集まりを返す（文字でない項目と空の文字は飛ばす）。"""
    return {entry for entry in entries if isinstance(entry, str) and entry}


def _latest_streak(recorded: list[str], seen: set[str]) -> int:
    """鍵があった回（古い順）を新しい方からたどり、続けて載った回の数を返す。"""
    streak = 0
    for run in reversed(recorded):
        if run not in seen:
            break
        streak += 1
    return streak


def build_rule_evaluation_symbol_runs(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(名前の時刻, 中身) の並びから、種類・市場・銘柄ごとに1行の表を作る。"""
    recorded: dict[tuple[str, str], list[str]] = {}
    runs: dict[tuple[str, str, str], list[str]] = {}
    for run, data in sorted(records, key=lambda r: r[0]):
        market = data.get("market")
        if market is None:
            continue
        for kind, key in SYMBOL_LISTS:
            entries = data.get(key)
            if not isinstance(entries, list):
                continue
            recorded.setdefault((kind, str(market)), []).append(run)
            for symbol in _symbols(entries):
                runs.setdefault((kind, str(market), symbol), []).append(run)

    order = {kind: i for i, (kind, _) in enumerate(SYMBOL_LISTS)}
    rows: list[list] = []
    for (kind, market, symbol), seen in sorted(
        runs.items(), key=lambda item: (order[item[0][0]], item[0][1], item[0][2])
    ):
        kind_runs = recorded[(kind, market)]
        streak = _latest_streak(kind_runs, set(seen))
        rows.append([kind, market, symbol, len(seen), seen[0], seen[-1], streak, len(kind_runs)])
    df = pd.DataFrame(rows, columns=SYMBOL_RUNS_COLUMNS)
    return df.astype({"runs": "int64", "latest_streak": "int64", "recorded_runs": "int64"})


def load_rule_evaluation_symbol_runs(record_dir: str, tail: int | None = None) -> pd.DataFrame:
    """record_dir の記録を読み、銘柄ごとの表を返す（tail を渡せば直近 N 回の記録だけ）。"""
    records = read_rule_evaluation_files(record_dir)
    if tail is not None:
        records = records[-tail:] if tail > 0 else []
    return build_rule_evaluation_symbol_runs(records)


def format_symbol_runs_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_str_cell)


def format_symbol_runs_csv(df: pd.DataFrame) -> str:
    """表を CSV にする。"""
    return df.to_csv(index=False, na_rep="null")
