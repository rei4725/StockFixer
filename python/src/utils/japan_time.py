"""日本時間の日時取得・整形ユーティリティ。"""

from __future__ import annotations

from datetime import date, datetime, timezone, tzinfo
from zoneinfo import ZoneInfo

JAPAN_TIMEZONE = ZoneInfo("Asia/Tokyo")
DEFAULT_JA_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S JST"
DEFAULT_UTC_DATETIME_FORMAT = "%Y-%m-%dT%H:%M:%S%z"
PREDICTED_AT_FORMAT = "%Y%m%d_%H%M%S"


def predicted_at_to_jst(predicted_at: object, local_tz: tzinfo | None) -> datetime | None:
    """predicted_at（プロセスの時計の YYYYMMDD_HHMMSS）を JST の時刻にする。読めなければ None。

    predicted_at は保存の側の datetime.now() なので、その時計の tzinfo（local_tz）を付けてから
    JST に直す。呼ぶ側はテストで差し替えられる自分の時計の tzinfo を渡す。
    """
    try:
        naive = datetime.strptime(str(predicted_at)[:15], PREDICTED_AT_FORMAT)
    except ValueError:
        return None
    return naive.replace(tzinfo=local_tz).astimezone(JAPAN_TIMEZONE)


def predicted_at_run_date(predicted_at: str) -> date | None:
    """予想の回の時刻（20261021_073000 か ISO 形式）から日付を読む。読めなければ None。"""
    try:
        return datetime.strptime(predicted_at[:15], PREDICTED_AT_FORMAT).date()
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(predicted_at).date()
    except (ValueError, TypeError):
        return None


def iso_week_name(day: date) -> str:
    """日付から ISO 週の名前（YYYY-Www）を返す。年は ISO の年、週は0で2桁に埋める。"""
    iso = day.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def iso_week_day(name: str, weekday: int) -> date:
    """ISO 週の名前（YYYY-Www）から、その週の weekday（月曜=1）の日付を返す。

    読めない名前は ValueError を投げる。
    """
    year, number = name.split("-W")
    return date.fromisocalendar(int(year), int(number), weekday)


def now_jst() -> datetime:
    """現在の日本時間を返す。"""
    return datetime.now(JAPAN_TIMEZONE)


def now_utc() -> datetime:
    """現在の UTC 時刻を返す。"""
    return datetime.now(timezone.utc)


def to_jst(value: datetime) -> datetime:
    """任意の日時を日本時間へ正規化する。"""
    if value.tzinfo is None:
        return value.replace(tzinfo=JAPAN_TIMEZONE)
    return value.astimezone(JAPAN_TIMEZONE)


def to_utc(value: datetime) -> datetime:
    """任意の日時を UTC へ正規化する。"""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def format_jst(value: datetime | None = None, fmt: str = DEFAULT_JA_DATETIME_FORMAT) -> str:
    """日本時間の書式済み文字列を返す。"""
    target = now_jst() if value is None else to_jst(value)
    return target.strftime(fmt)


def isoformat_jst(value: datetime | None = None) -> str:
    """日本時間の ISO 8601 文字列を返す。"""
    target = now_jst() if value is None else to_jst(value)
    return target.isoformat(timespec="seconds")


def isoformat_utc(value: datetime | None = None) -> str:
    """UTC の ISO 8601 文字列を返す。"""
    target = now_utc() if value is None else to_utc(value)
    return target.isoformat(timespec="seconds")


def parse_iso_datetime(value: str) -> datetime:
    """ISO 8601 文字列を datetime に変換する。"""
    normalized = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def format_jst_from_iso(
    value: str | None, fmt: str = DEFAULT_JA_DATETIME_FORMAT, fallback: str = "不明"
) -> str:
    """ISO 8601 文字列を JST 表示用文字列へ変換する。"""
    if not value:
        return fallback
    try:
        return format_jst(parse_iso_datetime(value), fmt=fmt)
    except ValueError:
        return value
