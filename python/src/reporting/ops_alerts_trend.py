"""results/ops_alerts の運用アラートの日次の記録を読み返し、日ごとに1行の表を作る（#2847）。

書く側（orchestration/jobs/alert_record.py、#2838）は1日1件の JSON で、損失上限・ドリフト・degraded の
連続回数が何日続いたか、いつ送れなかったかを見るにはファイルを1つずつ開くしかなかった。
ここでは読むだけで、日ごとに1行の表（DataFrame）にする。判定・連続回数・送り方・記録の書き方には効かない。

- 名前が YYYY-MM-DD.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす（drift_check_trend.py と同じ扱い）
- 無い項目は空（None）にし、0・False と分ける。rules の無い記録はルールの列をすべて空にする
- ルールの列は NF-303-1〜5 を必ず置き、記録に他のルールがあれば名前の順に足す
"""

from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import (
    format_drift_check_csv,
    format_drift_check_markdown,
    read_drift_check_files,
)

BASE_COLUMNS: list[str] = ["date", "dispatch", "triggered_rule_ids"]

DEFAULT_RULE_IDS: tuple[str, ...] = (
    "NF-303-1",
    "NF-303-2",
    "NF-303-3",
    "NF-303-4",
    "NF-303-5",
)


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _triggered_rule_ids(data: dict) -> str | None:
    ids = data.get("triggered_rule_ids")
    if not isinstance(ids, list):
        return None
    return ",".join(str(i) for i in ids)


def _rules(data: dict) -> dict[str, dict] | None:
    """rule_id ごとのルールの中身。rules が無い・リストでなければ None。"""
    rules = data.get("rules")
    if not isinstance(rules, list):
        return None
    by_id: dict[str, dict] = {}
    for rule in rules:
        if isinstance(rule, dict) and isinstance(rule.get("rule_id"), str):
            by_id[rule["rule_id"]] = rule
    return by_id


def rule_columns(rule_ids: list[str]) -> list[str]:
    """ルールごとの列の名前（triggered_<id>・count_<id>・threshold_<id> の順）。"""
    columns: list[str] = []
    for rule_id in rule_ids:
        columns += [f"triggered_{rule_id}", f"count_{rule_id}", f"threshold_{rule_id}"]
    return columns


def _rule_ids(records: list[tuple[str, dict]]) -> list[str]:
    extra: set[str] = set()
    for _, data in records:
        extra |= set((_rules(data) or {}).keys())
    return list(DEFAULT_RULE_IDS) + sorted(extra - set(DEFAULT_RULE_IDS))


def build_ops_alerts_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(日付, 中身) の並びから、日の順に1日1行の表を作る。"""
    rule_ids = _rule_ids(records)
    columns = BASE_COLUMNS + rule_columns(rule_ids)
    rows: list[dict] = []
    for date, data in sorted(records, key=lambda r: r[0]):
        row: dict[str, Any] = {
            "date": date,
            "dispatch": _text(data.get("dispatch")),
            "triggered_rule_ids": _triggered_rule_ids(data),
        }
        rules = _rules(data)
        for rule_id in rule_ids:
            rule = (rules or {}).get(rule_id, {})
            triggered = rule.get("triggered")
            row[f"triggered_{rule_id}"] = triggered if isinstance(triggered, bool) else None
            row[f"count_{rule_id}"] = _integer(rule.get("consecutive_count"))
            row[f"threshold_{rule_id}"] = _integer(rule.get("threshold"))
        rows.append(row)
    df = pd.DataFrame(rows, columns=columns)
    # 空が混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数・真偽の列にする
    types: dict[str, str] = {}
    for rule_id in rule_ids:
        types[f"triggered_{rule_id}"] = "boolean"
        types[f"count_{rule_id}"] = "Int64"
        types[f"threshold_{rule_id}"] = "Int64"
    return df.astype(types)


def load_ops_alerts_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、日ごとの表を返す。"""
    return build_ops_alerts_trend(read_drift_check_files(record_dir))


def format_ops_alerts_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_ops_alerts_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
