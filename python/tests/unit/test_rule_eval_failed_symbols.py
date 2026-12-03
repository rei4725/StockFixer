"""ユニットテスト: 週次ルール評価が落ちた銘柄の名前と銘柄でない失敗を分けて返し、知らせに出す（#2509）"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from src.backtest.rule_selector import evaluate_all_symbols
from src.orchestration.job_errors import NonRetryableJobError
from src.orchestration.jobs.rule_evaluation import finish_rule_evaluation

_SEL = "src.backtest.rule_selector"
_DU = "src.reporting.discord.discord_utils"

_BASE = [
    "**[ルール評価完了] 2026/12/06 21:00 JST**",
    "マーケット: jp",
]


def _backtest(**kwargs: Any) -> list[dict[str, Any]]:
    symbol = kwargs["symbol"]
    if symbol.startswith("X"):
        raise RuntimeError(f"boom {symbol}")
    return []


def _evaluate(symbols: list[str], held_fails: bool) -> dict[str, Any]:
    held = patch(f"{_SEL}.load_held_symbols", return_value=set())
    if held_fails:
        held = patch(f"{_SEL}.load_held_symbols", side_effect=RuntimeError("db down"))
    with (
        held,
        patch(f"{_SEL}.run_rule_backtest", side_effect=_backtest),
        patch(f"{_SEL}.delete_rule_best"),
        patch(f"{_SEL}.mark_rule_best_sell_only"),
        patch(f"{_SEL}.upsert_rule_best"),
    ):
        return evaluate_all_symbols("jp", "2023-01-01", "2026-01-01", symbols=symbols)


def _finish(summary: dict[str, Any]) -> tuple[str, bool]:
    raised = False
    with (
        patch(f"{_DU}.format_jst", return_value="2026/12/06 21:00 JST"),
        patch(f"{_DU}.send_webhook_text", return_value=True) as send,
    ):
        try:
            finish_rule_evaluation(summary, "jp")
        except NonRetryableJobError:
            raised = True
    return send.call_args.args[0], raised


def test_symbol_failures_and_held_failure_are_split() -> None:
    summary = _evaluate(["XA", "OK", "XB"], held_fails=True)

    assert summary["errors"] == 3
    assert summary["symbol_errors"] == 2
    assert summary["other_errors"] == 1
    assert summary["failed_symbols"] == ["jp/XA: boom XA", "jp/XB: boom XB"]

    body, raised = _finish(summary)
    assert raised
    assert "❌ 評価失敗: 2 銘柄（最優秀ルールの表が古いか欠けている）" in body
    assert "- jp/XA: boom XA" in body
    assert "- jp/XB: boom XB" in body
    assert "銘柄でない失敗: 1 件" in body


def test_many_failures_show_first_five_and_rest_count() -> None:
    symbols = [f"X{i}" for i in range(7)]
    summary = _evaluate(symbols, held_fails=False)

    assert summary["symbol_errors"] == 7
    assert summary["other_errors"] == 0
    assert summary["failed_symbols"] == [f"jp/X{i}: boom X{i}" for i in range(5)] + ["ほか 2 件"]

    body, raised = _finish(summary)
    assert raised
    assert "❌ 評価失敗: 7 銘柄" in body
    assert "- ほか 2 件" in body
    assert "jp/X5" not in body
    assert "銘柄でない失敗" not in body


def test_only_non_symbol_failure_still_fails_job() -> None:
    summary = _evaluate(["OK"], held_fails=True)

    assert summary["errors"] == 1
    assert summary["symbol_errors"] == 0
    assert summary["other_errors"] == 1
    assert summary["failed_symbols"] == []

    body, raised = _finish(summary)
    assert raised
    assert "評価失敗" not in body
    assert "銘柄でない失敗: 1 件" in body


def test_no_failure_body_unchanged() -> None:
    summary = _evaluate(["OK"], held_fails=False)
    assert summary["failed_symbols"] == []

    body, raised = _finish(summary)
    assert not raised
    expected = _BASE + [
        "評価銘柄数: 1",
        "有効ルール発見: 0 銘柄",
        "スキップ (有効ルールなし): 1 銘柄",
    ]
    assert body == "\n".join(expected)


@pytest.mark.parametrize("errors", [0, 3])
def test_old_dict_without_new_keys_body_unchanged(errors: int) -> None:
    summary = {"evaluated": 4, "effective": 1, "skipped": 0, "errors": errors}
    body, raised = _finish(summary)
    assert raised == (errors > 0)
    expected = _BASE + [
        "評価銘柄数: 4",
        "有効ルール発見: 1 銘柄",
        "スキップ (有効ルールなし): 0 銘柄",
    ]
    if errors:
        expected.append(f"❌ 評価失敗: {errors} 銘柄（最優秀ルールの表が古いか欠けている）")
    assert body == "\n".join(expected)
