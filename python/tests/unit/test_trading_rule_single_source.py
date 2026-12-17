"""ルールの型 TradingRule が backtest・rule_engine・domain で同じ Protocol であることを確かめる（#3506）。

週のルール評価（backtest）と本番の日次シグナル（rule_engine）が守るルールの型は、
src/domain/generated_rules.py の1か所にあり、2つの BC はそこから同じ名前で import し直すだけにする。
片方だけ形を変えてずれる（#642 と同じ形の事故）のを防ぐ。
"""

from __future__ import annotations

import src.backtest.rules as backtest_rules
import src.backtest.rules.base as backtest_base
import src.domain.generated_rules as domain_generated
import src.rule_engine.ports as rule_engine_ports
import src.rule_engine.rules as rule_engine_rules


def test_trading_rule_is_one_object_in_domain() -> None:
    domain_cls = domain_generated.TradingRule
    assert backtest_base.TradingRule is rule_engine_ports.TradingRule
    assert backtest_base.TradingRule is domain_cls
    assert rule_engine_ports.TradingRule is domain_cls
    assert backtest_rules.TradingRule is domain_cls
    assert rule_engine_rules.TradingRule is domain_cls
    assert domain_generated.GeneratedRule is domain_cls
