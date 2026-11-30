"""
HALF_KELLY と MAX_ORDERS_PER_RUN の、悪い値の扱い（#2288）。

- HALF_KELLY は nan・inf・0 以下・1 を超える値を、Settings を作る時（起動時）に落とす。
  未設定（None）は今のまま通し、モジュールの定数は KELLY_CAP の半分になる
- MAX_ORDERS_PER_RUN は負の値を起動時に落とす。0（新規を出さない）と既定の 5 は通す
"""

import pytest
from pydantic import ValidationError

import config.settings as settings_module
from config.settings import Settings
from config.trading_policy import KELLY_CAP


def test_half_kelly_unset_is_none_and_resolves_to_half_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HALF_KELLY", raising=False)
    assert Settings(_env_file=None).HALF_KELLY is None
    if settings_module.settings.HALF_KELLY is None:
        assert settings_module.HALF_KELLY == KELLY_CAP / 2


@pytest.mark.parametrize("raw", ["0.01", "0.25", "1"])
def test_half_kelly_in_range_is_accepted(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("HALF_KELLY", raw)
    assert Settings(_env_file=None).HALF_KELLY == float(raw)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "-0.1", "0", "1.5"])
def test_bad_half_kelly_fails_at_startup(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("HALF_KELLY", raw)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_max_orders_per_run_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAX_ORDERS_PER_RUN", raising=False)
    assert Settings(_env_file=None).MAX_ORDERS_PER_RUN == 5


@pytest.mark.parametrize("raw", ["0", "5"])
def test_max_orders_per_run_in_range_is_accepted(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("MAX_ORDERS_PER_RUN", raw)
    assert Settings(_env_file=None).MAX_ORDERS_PER_RUN == int(raw)


@pytest.mark.parametrize("raw", ["-1", "-5"])
def test_negative_max_orders_per_run_fails_at_startup(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("MAX_ORDERS_PER_RUN", raw)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
