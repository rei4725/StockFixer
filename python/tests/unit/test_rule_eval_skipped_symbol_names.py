"""週次ルール評価で有効ルールなしで行を消した銘柄と売りだけで残した銘柄の名前（#3253）のテスト。"""

import json
from datetime import datetime, timezone
from typing import Any
from unittest.mock import patch

from src.backtest.rule_selector import evaluate_all_symbols
from src.orchestration.jobs.rule_evaluation_record import write_rule_evaluation_record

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


_BAD = [_result("r_bad", 0.3, -100)]
_BY_SYMBOL = {
    "A": [_result("rsi_contrarian", 0.6, 1000)],
    "D": _BAD,  # 有効ルールなし・保有中
    "E": _BAD,  # 有効ルールなし・保有でない
    "B": [_result("bollinger_band", 0.7, 500)],
    "G": _BAD,  # 有効ルールなし・保有でない
    "F": _BAD,  # 有効ルールなし・保有中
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


def test_names_match_delete_and_mark_calls():
    """保有中と保有でない飛ばしが混ざる回で、2つの名前の list が delete と mark の銘柄に一致すること"""
    summary, calls = _run({"D", "F"})

    assert summary["skipped_deleted_symbols"] == calls["delete"] == ["E", "G"]
    assert summary["skipped_kept_sell_only_symbols"] == calls["mark"] == ["D", "F"]
    # 既存の数の鍵と DB の書き込みの呼ばれ方は変わらない
    assert summary["skipped"] == 4
    assert summary["skipped_kept_sell_only"] == 2
    assert summary["skipped"] - summary["skipped_kept_sell_only"] == len(
        summary["skipped_deleted_symbols"]
    )
    assert (summary["evaluated"], summary["effective"], summary["errors"]) == (6, 2, 0)
    assert summary["best_rule_counts"] == {"rsi_contrarian": 1, "bollinger_band": 1}
    assert calls["upsert"] == ["A", "B"] and calls["insert"] == ["D", "F"]


def test_held_unreadable_puts_all_skipped_in_kept():
    """保有を読めない回は、消した list が空で、飛ばした銘柄が全部残した list に入ること"""
    summary, calls = _run(RuntimeError("db down"))

    assert summary["skipped_deleted_symbols"] == [] == calls["delete"]
    assert summary["skipped_kept_sell_only_symbols"] == ["D", "E", "G", "F"] == calls["mark"]
    assert summary["skipped"] == 4 and summary["skipped_kept_sell_only"] == 4
    assert summary["errors"] == 1 and summary["other_errors"] == 1


def test_record_has_name_keys_and_null_when_missing(tmp_path):
    """記録の JSON に2つの鍵が入り、鍵の無い summary では null になること"""
    path = write_rule_evaluation_record(
        {
            "evaluated": 6,
            "effective": 2,
            "skipped": 4,
            "skipped_deleted_symbols": ["E", "G"],
            "skipped_kept_sell_only_symbols": ["D", "F"],
        },
        "jp",
        out_dir=str(tmp_path / "new"),
        now=datetime(2026, 12, 13, 17, 0, tzinfo=timezone.utc),
    )
    assert path is not None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["skipped_deleted_symbols"] == ["E", "G"]
    assert data["skipped_kept_sell_only_symbols"] == ["D", "F"]
    keys = list(data)
    assert keys[-3:] == [
        "skipped_deleted_symbols",
        "skipped_kept_sell_only_symbols",
        "recorded_at",
    ]

    old = write_rule_evaluation_record(
        {"evaluated": 5, "effective": 2, "skipped": 3},
        "jp",
        out_dir=str(tmp_path / "old"),
        now=datetime(2026, 12, 13, 17, 0, tzinfo=timezone.utc),
    )
    assert old is not None
    with open(old, encoding="utf-8") as f:
        old_data = json.load(f)
    assert "skipped_deleted_symbols" in old_data
    assert old_data["skipped_deleted_symbols"] is None
    assert old_data["skipped_kept_sell_only_symbols"] is None
