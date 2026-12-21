"""fetch_latest_vix の取り直し（#3765）。

^VIX の値の日付が、引けた最後の米国の営業日より古いときは1回だけ取り直し、
日付の新しい方を使う。取り直しても古ければ、遅れの営業日数を WARNING に出して値は使う。
12-16 の16時30分の発注が、朝に読めた 12-15 でなく 12-14 の値を読んだ本番の記録をもとにする。
"""

from datetime import date, datetime, timezone
from unittest.mock import patch

import pytest

from src.trading import vix_fetch

_LOGGER = "src.trading.risk_manager"


def _fixed_now(now_utc: datetime) -> type:
    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return now_utc.astimezone(tz) if tz else now_utc.replace(tzinfo=None)

    return _FixedDatetime


# 2026-12-16 07:31 UTC は米国東部の 12-16 02:31。引けた最後の米国の営業日は 12-15
_NOW_1216 = datetime(2026, 12, 16, 7, 31, tzinfo=timezone.utc)


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


def test_refetch_uses_newer_value_when_first_is_one_day_behind(caplog):
    caplog.set_level("INFO", logger=_LOGGER)
    with (
        patch.object(vix_fetch, "datetime", _fixed_now(_NOW_1216)),
        patch.object(
            vix_fetch,
            "_fetch_raw_vix_close",
            side_effect=[(24.61, date(2026, 12, 14)), (25.40, date(2026, 12, 15))],
        ) as raw,
        patch.object(vix_fetch, "_fetch_lag1_vix") as lag1,
    ):
        assert vix_fetch.fetch_latest_vix() == 25.40
    assert raw.call_count == 2
    lag1.assert_not_called()
    assert _warnings(caplog) == []


def test_still_behind_after_refetch_warns_once_with_days(caplog):
    caplog.set_level("INFO", logger=_LOGGER)
    with (
        patch.object(vix_fetch, "datetime", _fixed_now(_NOW_1216)),
        patch.object(
            vix_fetch,
            "_fetch_raw_vix_close",
            side_effect=[(24.61, date(2026, 12, 14)), (24.61, date(2026, 12, 14))],
        ) as raw,
    ):
        assert vix_fetch.fetch_latest_vix() == 24.61
    assert raw.call_count == 2
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "as_of=2026-12-14" in warnings[0]
    assert "1営業日" in warnings[0]


@pytest.mark.parametrize("second", [RuntimeError("network down"), None])
def test_refetch_failure_keeps_first_value(second, caplog):
    caplog.set_level("INFO", logger=_LOGGER)
    with (
        patch.object(vix_fetch, "datetime", _fixed_now(_NOW_1216)),
        patch.object(
            vix_fetch,
            "_fetch_raw_vix_close",
            side_effect=[(24.61, date(2026, 12, 14)), second],
        ) as raw,
        patch.object(vix_fetch, "_fetch_lag1_vix") as lag1,
    ):
        assert vix_fetch.fetch_latest_vix() == 24.61
    assert raw.call_count == 2
    lag1.assert_not_called()
    assert any("as_of=2026-12-14" in m for m in _warnings(caplog))


def test_refetch_older_value_keeps_first_value():
    with (
        patch.object(vix_fetch, "datetime", _fixed_now(_NOW_1216)),
        patch.object(
            vix_fetch,
            "_fetch_raw_vix_close",
            side_effect=[(24.61, date(2026, 12, 14)), (22.0, date(2026, 12, 11))],
        ),
    ):
        assert vix_fetch.fetch_latest_vix() == 24.61


@pytest.mark.parametrize(
    ("now_utc", "as_of"),
    [
        # 12-16 07:31 UTC: 引けた最後の日は 12-15
        (_NOW_1216, date(2026, 12, 15)),
        # 12-16 22:00 UTC は東部の 17:00。12-16 は引けた後なので 12-16 の値は新しい
        (datetime(2026, 12, 16, 22, 0, tzinfo=timezone.utc), date(2026, 12, 16)),
        # 12-26 07:31 UTC: 12-25 は休場日なので 12-24 の値は遅れていない
        (datetime(2026, 12, 26, 7, 31, tzinfo=timezone.utc), date(2026, 12, 24)),
        # 12-28（月）07:31 UTC: 週末と 12-25 の休場の後も 12-24 は遅れていない
        (datetime(2026, 12, 28, 7, 31, tzinfo=timezone.utc), date(2026, 12, 24)),
        # 12-19（土）: 週末は数えないので 12-18（金）の値は遅れていない
        (datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc), date(2026, 12, 18)),
    ],
)
def test_fresh_value_fetches_once_without_warning(now_utc, as_of, caplog):
    caplog.set_level("INFO", logger=_LOGGER)
    with (
        patch.object(vix_fetch, "datetime", _fixed_now(now_utc)),
        patch.object(vix_fetch, "_fetch_raw_vix_close", return_value=(25.40, as_of)) as raw,
    ):
        assert vix_fetch.fetch_latest_vix() == 25.40
    raw.assert_called_once()
    assert _warnings(caplog) == []


def test_lag1_fallback_is_not_refetched(caplog):
    """lag1 に戻した値は T-1 であり、^VIX の取り直しの対象にしない。"""
    caplog.set_level("INFO", logger=_LOGGER)
    with (
        patch.object(vix_fetch, "datetime", _fixed_now(_NOW_1216)),
        patch.object(vix_fetch, "_fetch_raw_vix_close", return_value=None) as raw,
        patch.object(vix_fetch, "_fetch_lag1_vix", return_value=(24.61, date(2026, 12, 14))),
    ):
        assert vix_fetch.fetch_latest_vix() == 24.61
    raw.assert_called_once()
