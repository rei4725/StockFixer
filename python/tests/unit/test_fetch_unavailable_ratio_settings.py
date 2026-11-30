"""
DAILY_FETCH_MAX_UNAVAILABLE_RATIO の、悪い値の扱い（#2289）。

- nan・inf・負の値・1 以上（百分率のつもりの 50 など）を、Settings を作る時（起動時）に落とす。
  nan や 1 以上では `>` の比べがいつも偽になり、取得と予想の欠けの止めが黙って外れるため
- 0（1件でも欠けたら止める）と既定の 0.5 は通す
- 既定の値での止める・止めないの結果は変わらない
"""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from config.settings import Settings
from src.orchestration.jobs.unavailable_gates import _rule_signals_mostly_unavailable


def test_default_is_half(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DAILY_FETCH_MAX_UNAVAILABLE_RATIO", raising=False)
    assert Settings(_env_file=None).DAILY_FETCH_MAX_UNAVAILABLE_RATIO == 0.5


@pytest.mark.parametrize("raw", ["0", "0.5"])
def test_in_range_is_accepted(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("DAILY_FETCH_MAX_UNAVAILABLE_RATIO", raw)
    assert Settings(_env_file=None).DAILY_FETCH_MAX_UNAVAILABLE_RATIO == float(raw)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "-0.1", "1", "50"])
def test_bad_ratio_fails_at_startup(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("DAILY_FETCH_MAX_UNAVAILABLE_RATIO", raw)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("n_unavailable, expected", [(5, False), (6, True)])
def test_default_gate_result_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, n_unavailable: int, expected: bool
) -> None:
    """既定の 0.5 では、ちょうど半分は止めず、半分を超えたら止める（比べは `>` のまま）。"""
    monkeypatch.setattr("config.settings.DAILY_FETCH_MAX_UNAVAILABLE_RATIO", 0.5)
    batch = SimpleNamespace(total=10, unavailable=[f"S{i}" for i in range(n_unavailable)])
    assert _rule_signals_mostly_unavailable(batch) is expected  # type: ignore[arg-type]
