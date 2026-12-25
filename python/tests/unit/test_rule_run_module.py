"""回の状態の入れ物 _RuleRun を execution/rule_run.py へ移したことの確かめ（#3873）。"""

from __future__ import annotations


def test_rule_execution_reads_rule_run_from_execution_module() -> None:
    """rule_execution の _RuleRun は execution.rule_run の同じクラスを読む。"""
    from src.trading import rule_execution
    from src.trading.execution import rule_run

    assert rule_execution._RuleRun is rule_run._RuleRun
