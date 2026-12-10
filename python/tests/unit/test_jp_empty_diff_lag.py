"""差分の足が空で東証の営業日の足が欠けた jp 銘柄を、休場日だけの空きと分けて控えるテスト（#2320）"""

from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from tests.unit.macro_frames_stub import additional_macro_frame, cross_asset_frame

from src.domain.types import BatchResult, StaleBarLag
from src.market_data import stale_bar_lag
from src.market_data.pipeline import fetch_stock_data_with_features, run_batch_pipeline
from src.market_data.stale_bar_lag import reset_stale_bar_lags, take_stale_bar_lags

_PIPE = "src.market_data.pipeline"

# 2026-10-22（木）の東証の引けの後 16:00 JST と、場中 10:00 JST
_JP_CLOSED = datetime(2026, 10, 22, 7, 0, tzinfo=timezone.utc)
_JP_OPEN = datetime(2026, 10, 22, 1, 0, tzinfo=timezone.utc)


def _bars(start: str, end: str) -> pd.DataFrame:
    dates = pd.bdate_range(start, end)
    n = len(dates)
    return pd.DataFrame(
        {
            "Open": np.linspace(100, 120, n),
            "High": np.linspace(101, 121, n),
            "Low": np.linspace(99, 119, n),
            "Close": np.linspace(100, 120, n),
            "Volume": np.full(n, 3000),
        },
        index=dates,
    )


def _run(market: str, db_last: str, end_date: str, now_utc: datetime):
    """DB は db_last まで、差分の足は空で返す形で日次の取得を動かす"""
    reset_stale_bar_lags()
    with (
        patch("src.market_data.bar_close._utcnow", return_value=now_utc),
        patch(f"{_PIPE}.get_raw_ohlcv_from_db", return_value=_bars("2026-06-01", db_last)),
        patch(f"{_PIPE}.should_fetch_fresh_data", return_value=True),
        patch(f"{_PIPE}.get_stock_data", return_value=pd.DataFrame()),
        patch(f"{_PIPE}.save_raw_ohlcv"),
        patch(f"{_PIPE}.fetch_cross_asset_features", side_effect=cross_asset_frame),
        patch(f"{_PIPE}.fetch_additional_macro_features", side_effect=additional_macro_frame),
        patch(f"{_PIPE}.fetch_news_sentiment_with_llm", return_value=None),
        patch(f"{_PIPE}.fetch_pageview_features", return_value=None),
        patch(f"{_PIPE}.resolve_article", return_value=None),
        patch.object(stale_bar_lag, "logger") as lag_logger,
    ):
        result = fetch_stock_data_with_features(
            market=market, symbol="7203", start_date="2021-10-22", end_date=end_date
        )
    warnings = [str(call.args[0]) for call in lag_logger.warning.call_args_list]
    return result, take_stale_bar_lags(), warnings


@pytest.mark.parametrize("db_last, days", [("2026-10-21", 1), ("2026-10-20", 2), ("2026-10-19", 3)])
def test_jp_lag_within_line_is_warned_and_recorded(db_last, days):
    """遅れ1〜3営業日の jp 銘柄は、市場・銘柄・最新の足・遅れつきの WARNING と控えに残る"""
    result, lags, warnings = _run("jp", db_last, "2026-10-22", _JP_CLOSED)

    assert result is not None and result[2] is not None  # 特徴量は今までどおり作る
    assert lags == [StaleBarLag("jp", "7203", db_last, days)]
    assert len(warnings) == 1
    assert "jp/7203" in warnings[0]
    assert db_last in warnings[0]
    assert f"{days}日" in warnings[0]


def test_holiday_only_gap_stays_success_without_record():
    """休場日だけの空き（2026-11-23 勤労感謝の日の明けの朝、遅れ0）は成功で控えに入らない"""
    morning = datetime(2026, 11, 23, 22, 32, tzinfo=timezone.utc)  # 11-24 07:32 JST

    result, lags, warnings = _run("jp", "2026-11-20", "2026-11-24", morning)

    assert result is not None and result[2] is not None
    assert lags == []
    assert warnings == []


def test_unclosed_today_is_not_counted_as_lag():
    """場中の回（10:00 JST）は、まだ引けていない当日を遅れに数えない"""
    _, lags_open, _ = _run("jp", "2026-10-21", "2026-10-22", _JP_OPEN)
    _, lags_two, _ = _run("jp", "2026-10-20", "2026-10-22", _JP_OPEN)

    assert lags_open == []
    assert lags_two == [StaleBarLag("jp", "7203", "2026-10-20", 1)]


def test_lag_over_line_is_still_skipped_without_record():
    """遅れが線を超えた銘柄は今までどおりスキップし、この控えには入れない（Issue 815）"""
    result, lags, _ = _run("jp", "2026-10-15", "2026-10-22", _JP_CLOSED)

    assert result is None
    assert lags == []


# 2026-12-08（火）の米国の引けの後 17:35 ET と、場中 10:00 ET
_US_CLOSED = datetime(2026, 12, 8, 22, 35, tzinfo=timezone.utc)
_US_OPEN = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)


def test_us_one_day_lag_is_recorded_and_carried_to_fetch_record():
    """us で米国の営業日が1日遅れ（引けの後）なら、控えに残り build_fetch_record に載る（#3027）"""
    from src.orchestration.jobs.fetch_record import StaleBarSymbol, build_fetch_record

    result, lags, warnings = _run("us", "2026-12-07", "2026-12-08", _US_CLOSED)

    assert result is not None and result[2] is not None  # 特徴量は今までどおり作る
    assert lags == [StaleBarLag("us", "7203", "2026-12-07", 1)]
    assert len(warnings) == 1
    assert "us/7203" in warnings[0]
    assert "米国" in warnings[0]

    record = build_fetch_record(1, BatchResult(succeeded=[], stale_bar_lags=lags))

    assert record.stale_bar_symbols == [
        StaleBarSymbol(market="us", symbol="7203", last_bar="2026-12-07", days=1)
    ]
    assert [(c.market, c.stale_bar_lags) for c in record.markets] == [("us", 1)]


def test_us_holiday_only_gap_and_unclosed_today_are_not_recorded():
    """米国の休場日（2026-11-26 感謝祭）だけの空きと、まだ引けていない当日は控えに入らない"""
    thanksgiving_evening = datetime(2026, 11, 26, 23, 0, tzinfo=timezone.utc)  # 18:00 ET

    _, lags_holiday, warnings_holiday = _run("us", "2026-11-25", "2026-11-26", thanksgiving_evening)
    _, lags_open, warnings_open = _run("us", "2026-12-07", "2026-12-08", _US_OPEN)

    assert lags_holiday == []
    assert warnings_holiday == []
    assert lags_open == []
    assert warnings_open == []


def test_notify_stale_bar_lags_is_jp_only():
    """us だけの控えは知らせず、jp と us が混ざっても知らせは jp の分だけ1通にする（#3027）"""
    from src.orchestration.jobs import unavailable_gates

    us_lag = StaleBarLag("us", "ORCL", "2026-12-07", 1)
    jp_lag = StaleBarLag("jp", "7203", "2026-12-07", 1)

    with patch.object(unavailable_gates, "_notify_stage_failure") as notify:
        unavailable_gates._notify_stale_bar_lags(10, BatchResult(stale_bar_lags=[us_lag]))
    notify.assert_not_called()

    with patch.object(unavailable_gates, "_notify_stage_failure") as notify:
        unavailable_gates._notify_stale_bar_lags(10, BatchResult(stale_bar_lags=[us_lag, jp_lag]))
    notify.assert_called_once()
    message = str(notify.call_args.args[1])
    assert "1 件" in message
    assert "jp_7203" in message
    assert "ORCL" not in message


def test_batch_result_carries_lags_through_db_write():
    """回の控えは run_batch_pipeline の結果に載り、前の回の控えは消える"""
    stale_bar_lag.note_empty_diff("jp", "OLD", pd.Timestamp("2026-10-19"), "2026-10-22")

    def fake_fetch(market, symbol, **_kwargs):
        with patch("src.market_data.bar_close._utcnow", return_value=_JP_CLOSED):
            stale_bar_lag.note_empty_diff(market, symbol, pd.Timestamp("2026-10-21"), "2026-10-22")
        return None

    with (
        patch(f"{_PIPE}.fetch_stock_data_with_features", side_effect=fake_fetch),
        patch(f"{_PIPE}.write_batch_to_db", side_effect=lambda batch, *a, **k: batch) as write,
    ):
        batch = run_batch_pipeline([{"market": "jp", "symbol": "1333"}])

    assert batch.stale_bar_lags == [StaleBarLag("jp", "1333", "2026-10-21", 1)]
    write.assert_called_once()


def test_write_batch_to_db_keeps_lags():
    """フェーズ2の結果にも控えを残す"""
    from src.market_data.batch_db_write import write_batch_to_db

    lag = StaleBarLag("jp", "1333", "2026-10-21", 1)
    batch = BatchResult(stale_bar_lags=[lag])

    final = write_batch_to_db(batch, lambda *a: None, lambda *a: None, None)

    assert final.stale_bar_lags == [lag]
