"""組み込みのルール6つが rule_engine と backtest で同じクラスであることを確かめる（#3474）。

週のルール評価（backtest）と本番の日次シグナル（rule_engine）が同じコードを使うよう、
クラスは src/domain/technical_rules.py の1か所にあり、2つのモジュールはそこから
import し直すだけにする。片方だけを直してずれる（#642）のを防ぐ。
"""

from __future__ import annotations

import pytest

import src.backtest.rules.technical as backtest_technical
import src.domain.technical_rules as domain_technical
import src.rule_engine.rules.technical as rule_engine_technical

_RULE_CLASS_NAMES = [
    "VolumeBreakoutRule",
    "EMAMomentumRule",
    "RSIContrarianRule",
    "BollingerBandRule",
    "MACDRSIRule",
    "VolatilityBreakoutRule",
]


@pytest.mark.parametrize("class_name", _RULE_CLASS_NAMES)
def test_rule_engine_and_backtest_share_the_same_class(class_name: str) -> None:
    rule_engine_cls = getattr(rule_engine_technical, class_name)
    backtest_cls = getattr(backtest_technical, class_name)
    assert rule_engine_cls is backtest_cls


@pytest.mark.parametrize("class_name", _RULE_CLASS_NAMES)
def test_rule_class_lives_in_domain(class_name: str) -> None:
    assert getattr(rule_engine_technical, class_name) is getattr(domain_technical, class_name)
    assert getattr(backtest_technical, class_name) is getattr(domain_technical, class_name)


def test_rule_engine_ema_ignores_precomputed_columns_for_non_default_windows() -> None:
    import numpy as np
    import pandas as pd

    n = 40
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    close = np.linspace(1000.0, 1200.0, n)
    # 前もって計算した列は下げ（fast < slow）を示すが、窓 5/10 では列を使わず
    # 終値から計算するので、上げの終値では売りにならない（#642）。
    df = pd.DataFrame(
        {"Close": close, "ema_fast": close - 100.0, "ema_slow": close + 100.0},
        index=idx,
    )
    sig = rule_engine_technical.EMAMomentumRule(fast_window=5, slow_window=10).generate_signal(df)
    assert (sig != -1).all()
