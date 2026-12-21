"""紙の保有の評価の終値が、引けた最後の東証の営業日より古いときの取り直し（#3773）"""

import math
from datetime import datetime
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.domain.ports import MarketDataPort
from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.paper import paper_broker
from src.trading.brokers.paper.paper_broker import PaperBroker

_JST = ZoneInfo("Asia/Tokyo")
_LOGGER = "src.trading.brokers.paper.paper_broker"


def _bar(day: str, close: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"Open": [close], "High": [close], "Low": [close], "Close": [close]},
        index=pd.to_datetime([day]),
    )


def _broker(*results) -> tuple[PaperBroker, MagicMock]:
    market_data = MagicMock(spec=MarketDataPort)
    market_data.get_ohlcv.side_effect = list(results)
    return PaperBroker(market_data, InMemoryTradeDiffSink()), market_data


def _at(monkeypatch, now: datetime) -> None:
    monkeypatch.setattr(paper_broker, "_today_jst", lambda: now.date())
    monkeypatch.setattr(paper_broker, "_now_jst", lambda: now)


# 2026-12-17 木、2026-12-18 金。8:50 の引けの前は、引けた最後の営業日は前の日（12-17）
_FRI_0850 = datetime(2026, 12, 18, 8, 50, tzinfo=_JST)


def test_refetches_once_and_uses_newer_bar(monkeypatch):
    """1営業日古い足なら1回だけ取り直し、新しい足の終値を返す"""
    _at(monkeypatch, _FRI_0850)
    broker, md = _broker(_bar("2026-12-16", 1000.0), _bar("2026-12-17", 900.0))

    assert broker._latest_close("7203") == pytest.approx(900.0)
    assert md.get_ohlcv.call_count == 2


def test_no_refetch_when_bar_is_latest_closed_day(monkeypatch):
    """引けた最後の営業日の足なら取り直さない"""
    _at(monkeypatch, _FRI_0850)
    broker, md = _broker(_bar("2026-12-17", 900.0))

    assert broker._latest_close("7203") == pytest.approx(900.0)
    assert md.get_ohlcv.call_count == 1


def test_after_close_counts_today(monkeypatch):
    """引けの後は今日の足が無ければ遅れとして取り直す"""
    _at(monkeypatch, datetime(2026, 12, 18, 16, 0, tzinfo=_JST))
    broker, md = _broker(_bar("2026-12-17", 900.0), _bar("2026-12-18", 950.0))

    assert broker._latest_close("7203") == pytest.approx(950.0)
    assert md.get_ohlcv.call_count == 2


def test_still_stale_warns_behind_days_and_uses_value(monkeypatch, caplog):
    """取り直してもまだ古いなら、遅れの営業日数つきの WARNING を出し、値は使う"""
    _at(monkeypatch, _FRI_0850)
    broker, md = _broker(_bar("2026-12-15", 1000.0), _bar("2026-12-15", 1000.0))

    with caplog.at_level("WARNING", logger=_LOGGER):
        assert broker._latest_close("7203") == pytest.approx(1000.0)
    assert md.get_ohlcv.call_count == 2
    assert any("2営業日遅れ" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "second",
    [RuntimeError("network down"), pd.DataFrame(), _bar("2026-12-17", math.nan)],
    ids=["exception", "empty", "nan"],
)
def test_refetch_failure_falls_back_to_first(monkeypatch, caplog, second):
    """取り直しが例外・空・NaN なら1回目の足の扱いに戻る（値を使い、遅れを WARNING に出す）"""
    _at(monkeypatch, _FRI_0850)
    broker, md = _broker(_bar("2026-12-16", 1000.0), second)

    with caplog.at_level("WARNING", logger=_LOGGER):
        assert broker._latest_close("7203") == pytest.approx(1000.0)
    assert md.get_ohlcv.call_count == 2
    assert any("1営業日遅れ" in r.getMessage() for r in caplog.records)


def test_holiday_weekdays_not_counted_after_new_year(monkeypatch, caplog):
    """年末年始（12-31 木・1-1 金の休場）の直後の 8:50 は、休場の前の営業日の足を遅れと数えない"""
    _at(monkeypatch, datetime(2027, 1, 4, 8, 50, tzinfo=_JST))
    broker, md = _broker(_bar("2026-12-30", 1000.0))

    with caplog.at_level("WARNING", logger=_LOGGER):
        assert broker._latest_close("7203") == pytest.approx(1000.0)
    assert md.get_ohlcv.call_count == 1
    assert not [r for r in caplog.records if "遅れ" in r.getMessage()]


def test_price_max_age_cap_still_applies(monkeypatch):
    """7暦日より古い足（売買停止など）は、取り直さず評価できない（NaN）のまま"""
    _at(monkeypatch, _FRI_0850)
    broker, md = _broker(_bar("2026-12-10", 1000.0))

    assert math.isnan(broker._latest_close("7203"))
    assert md.get_ohlcv.call_count == 1
