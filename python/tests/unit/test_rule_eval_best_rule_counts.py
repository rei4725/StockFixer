"""週次ルール評価の選ばれたルールごとの数と売りだけで残した数（#2722）のテスト。"""

import json
from datetime import datetime, timezone
from typing import Any
from unittest.mock import patch

import pandas as pd

from src.backtest.rule_selector import evaluate_all_symbols
from src.orchestration.jobs.rule_evaluation_record import write_rule_evaluation_record
from src.reporting.rule_evaluation_trend import (
    format_rule_evaluation_csv,
    load_rule_evaluation_trend,
)

_MOD = "src.backtest.rule_selector"


def _result(rule: str, win_rate: float, net_profit: float) -> dict[str, Any]:
    return {
        "rule": rule,
        "win_rate": win_rate,
        "net_profit": net_profit,
        "num_trades": 10,
        "profit_factor": 1.5,
        "max_drawdown": -0.05,
    }


_BY_SYMBOL = {
    "A": [_result("rsi_contrarian", 0.6, 1000)],
    "B": [_result("bollinger_band", 0.7, 500)],
    "C": [_result("rsi_contrarian", 0.65, 800)],
    "D": [_result("r_bad", 0.3, -100)],  # 有効ルールなし・保有中
    "E": [_result("r_bad", 0.3, -100)],  # 有効ルールなし・保有でない
    "F": [_result("r_bad", 0.3, -100)],  # 有効ルールなし・保有中
}


def _run(held: Any) -> tuple[dict, dict]:
    def backtest(**kwargs: Any) -> list[dict]:
        return _BY_SYMBOL[kwargs["symbol"]]

    held_patch = (
        patch(f"{_MOD}.load_held_symbols", side_effect=held)
        if isinstance(held, Exception)
        else patch(f"{_MOD}.load_held_symbols", return_value=held)
    )
    with (
        held_patch,
        patch(f"{_MOD}.run_rule_backtest", side_effect=backtest),
        patch(f"{_MOD}.upsert_rule_best") as upsert,
        patch(f"{_MOD}.delete_rule_best") as delete,
        patch(f"{_MOD}.mark_rule_best_sell_only") as mark,
        patch(f"{_MOD}._insert_sell_only_row") as insert,
    ):
        summary = evaluate_all_symbols("jp", "2024-01-01", "2024-12-31", symbols=list(_BY_SYMBOL))
        calls = {
            "upsert": [c.kwargs["symbol"] for c in upsert.call_args_list],
            "delete": [c.kwargs["symbol"] for c in delete.call_args_list],
            "mark": [c.kwargs["symbol"] for c in mark.call_args_list],
            "insert": [c.args[1] for c in insert.call_args_list],
        }
    return summary, calls


def test_counts_best_rules_and_kept_sell_only():
    """有効のルールが2種類ある回と、保有中と保有でないものが混ざる回で数が合うこと"""
    summary, calls = _run({"D", "F"})

    assert summary["best_rule_counts"] == {"rsi_contrarian": 2, "bollinger_band": 1}
    assert summary["skipped_kept_sell_only"] == 2
    # 今の7つの鍵の値は変わらない
    assert {k: summary[k] for k in ("evaluated", "effective", "skipped", "errors")} == {
        "evaluated": 6,
        "effective": 3,
        "skipped": 3,
        "errors": 0,
    }
    assert (summary["symbol_errors"], summary["other_errors"], summary["failed_symbols"]) == (
        0,
        0,
        [],
    )
    # DB の書き込みの呼ばれ方は変わらない
    assert calls == {
        "upsert": ["A", "B", "C"],
        "delete": ["E"],
        "mark": ["D", "F"],
        "insert": ["D", "F"],
    }


def test_held_unreadable_counts_all_skipped_as_kept():
    """保有を読めない回は、有効ルールなしの銘柄をすべて売りだけで残した数に入れること"""
    summary, calls = _run(RuntimeError("db down"))

    assert summary["skipped"] == 3
    assert summary["skipped_kept_sell_only"] == 3
    assert summary["errors"] == 1 and summary["other_errors"] == 1
    assert calls["delete"] == [] and calls["mark"] == ["D", "E", "F"]


def test_record_and_trend_have_new_keys(tmp_path):
    """記録の JSON に2つの鍵が入り、流れの表に2つの列が出て、古い記録は欠けになること"""
    path = write_rule_evaluation_record(
        {
            "evaluated": 6,
            "effective": 3,
            "skipped": 3,
            "errors": 0,
            "skipped_kept_sell_only": 2,
            "best_rule_counts": {"rsi_contrarian": 2, "bollinger_band": 1},
        },
        "jp",
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc),
    )
    assert path is not None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["skipped_kept_sell_only"] == 2
    assert data["best_rule_counts"] == {"rsi_contrarian": 2, "bollinger_band": 1}

    # 2つの鍵の無い古い記録
    (tmp_path / "2026-11-30_030000.json").write_text(
        json.dumps({"market": "jp", "evaluated": 5, "effective": 2, "skipped": 3}), "utf-8"
    )
    df = load_rule_evaluation_trend(str(tmp_path))
    assert list(df.columns)[-2:] == ["skipped_kept_sell_only", "best_rule_counts"]
    old, new = df.iloc[0], df.iloc[1]
    assert pd.isna(old["skipped_kept_sell_only"]) and pd.isna(old["best_rule_counts"])
    assert new["skipped_kept_sell_only"] == 2
    assert new["best_rule_counts"] == "bollinger_band=1 rsi_contrarian=2"

    lines = format_rule_evaluation_csv(df).splitlines()
    assert lines[1].endswith(",null,null")
    assert lines[2].endswith(",2,bollinger_band=1 rsi_contrarian=2")
