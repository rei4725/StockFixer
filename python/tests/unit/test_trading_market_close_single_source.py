"""trading が持つ引けの時刻とタイムゾーンが、domain/market_close.py の表から読まれているか（#2121）"""

from src.domain.market_close import MARKET_CLOSE
from src.trading import daily_loss_window
from src.trading.brokers.paper import bar_timing
from src.trading.regime_leverage_strategy import bar_calendar


def test_paper_bar_timing_reads_jp_close_from_table() -> None:
    tz, close_time = MARKET_CLOSE["jp"]
    assert bar_timing._JP_CLOSE == close_time
    # 同じ値を手で持つのではなく、表の値そのものを読む
    assert bar_timing._JP_CLOSE is close_time
    assert bar_timing._JST == tz.key


def test_regime_leverage_reads_us_close_from_table() -> None:
    tz, close_time = MARKET_CLOSE["us"]
    assert bar_calendar._US_MARKET_CLOSE == close_time
    assert bar_calendar._US_MARKET_CLOSE is close_time
    assert bar_calendar._US_MARKET_TZ == tz
    assert bar_calendar._US_MARKET_TZ is tz


def test_daily_loss_window_reads_jp_close_from_table() -> None:
    tz, close_time = MARKET_CLOSE["jp"]
    assert daily_loss_window._SAME_DAY_FROM_JST == close_time
    # 同じ値を手で持つのではなく、表の値そのものを読む
    assert daily_loss_window._SAME_DAY_FROM_JST is close_time
    assert daily_loss_window._JST == tz
    assert daily_loss_window._JST is tz
