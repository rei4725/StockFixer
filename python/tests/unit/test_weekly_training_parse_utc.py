"""weekly_training._parse_utc が ISO の時刻を UTC の datetime にする（#2552）。"""

import sys
from datetime import datetime, timedelta, timezone

from src.orchestration.jobs.weekly_training import _parse_utc


def test_z_suffix_is_utc():
    assert _parse_utc("2026-12-01T03:00:00Z") == datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc)


def test_offset_is_kept():
    parsed = _parse_utc("2026-12-01T12:00:00+09:00")
    assert parsed is not None
    assert parsed.utcoffset() == timedelta(hours=9)
    assert parsed == datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc)


def test_naive_is_treated_as_utc():
    assert _parse_utc("2026-12-01T03:00:00") == datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc)


def test_unreadable_string_is_none():
    assert _parse_utc("not-a-time") is None


def test_none_is_none():
    assert _parse_utc(None) is None


def test_runtime_fromisoformat_reads_z():
    """本番の 3.12 と同じく、3.11 からの fromisoformat は Z を読む。"""
    assert sys.version_info >= (3, 11)
    assert datetime.fromisoformat("2026-12-01T03:00:00Z").tzinfo is not None
