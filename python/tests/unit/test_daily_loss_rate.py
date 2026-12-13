"""daily_loss_rate.resolve_daily_loss_rate を直接呼ぶテスト（#3227）"""

import math
from unittest.mock import MagicMock

import pytest

from src.trading.daily_loss_rate import resolve_daily_loss_rate


def test_nan_settings_rate_falls_back_to_default_with_one_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """環境変数が無く settings の率が nan なら、既定の率を返し WARNING を1行出す"""
    monkeypatch.delenv("MAX_DAILY_LOSS_RATE", raising=False)
    monkeypatch.setenv("DISABLE_DAILY_LOSS_GUARD", "")
    log = MagicMock()

    rate = resolve_daily_loss_rate(math.nan, 0.02, log)

    assert rate == 0.02
    assert log.warning.call_count == 1
    log.info.assert_not_called()
