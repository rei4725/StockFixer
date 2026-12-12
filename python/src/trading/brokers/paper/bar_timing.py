"""ペーパーの約定で、注文と足の日付・時刻を JST で比べる関数（paper_broker から分けた）"""

from datetime import date, datetime, time, timedelta
from typing import Any

import pandas as pd

from src.domain.jp_market_holidays import is_jp_business_day
from src.domain.market_close import MARKET_CLOSE
from src.trading.brokers.paper import settle_outcome as so
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 東証のタイムゾーンと引け（JST）。表から読む（#2121）。
# 引けより後に出た注文は、その日の足で約定させない（#1312）
_JST: str = MARKET_CLOSE["jp"][0].key
_JP_CLOSE: time = MARKET_CLOSE["jp"][1]

# 据え置いた指値の判定に取る足の長さ。有効な日が窓から落ちないよう5営業日を取る（#3073）
HELD_SETTLE_PERIOD: str = "5d"
# 有効な日の行が読めないまま、この営業日数がたった据え置きの指値は失効させる（#3073）
HELD_NO_BAR_EXPIRE_BDAYS: int = 3


def parse_predicted_date(predicted_at: Any) -> date | None:
    """predicted_at（例: "20260213_142903"）からシグナルを作った日を返す。読めなければ None"""
    if not predicted_at:
        return None
    text = str(predicted_at)
    try:
        return datetime.strptime(text[:8], "%Y%m%d").date()
    except ValueError:
        pass
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        logger.warning(f"[paper] predicted_at を日付として読めません: {text}")
        return None


def bar_date_jst(index_value: Any) -> date:
    """OHLCV の行の日付を JST の日付で返す（tz なしの index はそのまま日付とみなす）"""
    ts = pd.Timestamp(index_value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(_JST)
    return ts.date()


def created_after_bar_close(created_at: Any, bar_date: date) -> bool:
    """注文が足の日の東証の引け（15:30 JST）以後に出たか（#1312）

    created_at の列は tz 無しの timestamp で、DB のセッションは UTC のため、tz の無い値は UTC とみなす。
    足の日より後の日に出た注文は、足が今日の行に限られるため本番では起きず、見ない。
    """
    if created_at is None:
        return False
    ts = pd.Timestamp(created_at)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    created_jst = ts.tz_convert(_JST)
    return created_jst.date() == bar_date and created_jst.time() >= _JP_CLOSE


def bar_closed(bar_date: date, now: datetime) -> bool:
    """足の日の東証の引け（15:30 JST）を now（tz つき）が過ぎ、足が1日の値動きを持つか（#2108）"""
    close_at = pd.Timestamp(datetime.combine(bar_date, _JP_CLOSE)).tz_localize(_JST)
    return pd.Timestamp(now) >= close_at


def bar_close_utc(bar_date: date) -> datetime:
    """足の日の東証の引け（15:30 JST）を tz 無しの UTC で返す（#2999）

    filled_at の列は tz 無しの timestamp で、DB のセッションは UTC のため、UTC の値で書く。
    """
    close_at = pd.Timestamp(datetime.combine(bar_date, _JP_CLOSE)).tz_localize(_JST)
    return close_at.tz_convert("UTC").tz_localize(None).to_pydatetime()


def held_due_date(signal_date: date | None, created_at: Any) -> date | None:
    """注文が有効な最初の東証の営業日を返す（#3029、#3073）。created_at が無ければ None

    有効な日は、注文を出した日（引けの後に出たら次の日）とシグナルの次の日の遅い方から数えた
    最初の営業日である。held_bar_due と 9:05 の約定が同じ数え方を使う。
    """
    if created_at is None:
        return None
    ts = pd.Timestamp(created_at)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")  # created_at の列は tz 無しの UTC
    created = ts.tz_convert(_JST)
    day = created.date()
    if created.time() >= _JP_CLOSE:
        day += timedelta(days=1)
    if signal_date is not None and day <= signal_date:
        day = signal_date + timedelta(days=1)
    while not is_jp_business_day(day):
        day += timedelta(days=1)
    return day


def held_limit_bar_position(
    hist: pd.DataFrame,
    signal_date: date | None,
    created_at: Any,
    today: date,
    now: datetime,
) -> int | None:
    """場中の足で据え置いた指値を判定する、今日より前の引けた足の位置（#2108）

    注文が有効な日（held_due_date）が今日より前で、その日の足が引けていればその位置を返す。
    ほかの日の足は使わない（#3073）。無ければ None。
    """
    due = held_due_date(signal_date, created_at)
    if due is None or due >= today:
        return None
    for pos in range(len(hist)):
        day = bar_date_jst(hist.index[pos])
        if day == due and bar_closed(day, now):
            return pos
    return None


def business_days_after(start: date, end: date) -> int:
    """start の次の日から end までの東証の営業日の数"""
    count = 0
    day = start + timedelta(days=1)
    while day <= end:
        if is_jp_business_day(day):
            count += 1
        day += timedelta(days=1)
    return count


def held_due_bar_missing(
    hist: pd.DataFrame, signal_date: date | None, created_at: Any, today: date
) -> bool:
    """有効な日が今日より前なのに、その日の行が足に無いか（#3073）"""
    due = held_due_date(signal_date, created_at)
    if due is None or due >= today:
        return False
    return all(bar_date_jst(ix) != due for ix in hist.index)


def choose_settle_bar(
    hist: pd.DataFrame,
    symbol: str,
    market: str | None,
    predicted_at: Any,
    created_at: Any,
    is_limit: bool,
    today: date,
    now: datetime,
) -> tuple[int | None, date, tuple[str, str] | None]:
    """約定に使う足の位置と日を選び、約定させずに据え置くかを決める（paper_broker から分けた）

    返すのは (held_pos, bar_date, hold)。held_pos は据え置いた指値を判定する引けた足の位置で、
    None なら最後の足を使う。hold は据え置かないとき None、据え置くとき (outcome, reason)。
    """
    # 9:05 時点で当日の行がまだ無いと、最後の行はシグナルを作った日以前の行になる。
    # その行で約定させると前営業日の値段で約定してしまうため、pending のまま
    # 据え置いて次回リトライさせる（当日の値を見ていないので指値の失効も判断しない）。
    signal_date = parse_predicted_date(predicted_at)
    bar_date = bar_date_jst(hist.index[-1])
    # 場中の足で据え置いた指値は、次の回で前の日の引けた足で判定する（#2108）
    held_pos = None
    if is_limit and market != "us":
        held_pos = held_limit_bar_position(hist, signal_date, created_at, today, now)
    if held_pos is not None:
        bar_date = bar_date_jst(hist.index[held_pos])
        logger.info(f"[paper] {symbol}: 据え置いた指値を引けた足（足={bar_date}）で判定する")
        return held_pos, bar_date, None
    # 有効な日の行が足に無い指値は、ほかの日の足で約定も失効もさせない（#3073）
    if is_limit and market != "us" and held_due_bar_missing(hist, signal_date, created_at, today):
        due = held_due_date(signal_date, created_at)
        if due is not None and business_days_after(due, today) >= HELD_NO_BAR_EXPIRE_BDAYS:
            # 有効な日から3営業日たっても読めない1日限りの指値は、約定させずに失効させる
            logger.warning(f"[paper] {symbol}: 有効な日={due} の行が読めないまま失効させる")
            return None, bar_date, (so.EXPIRED, f"有効な日の行が読めないまま失効（有効な日={due}）")
        logger.warning(
            f"[paper] {symbol}: 指値の有効な日の行が足に無い（有効な日={due}）"
            "ため約定スキップ（pending 据え置き）"
        )
        return None, bar_date, (so.HELD_NO_BAR, f"有効な日の行が足に無い（有効な日={due}）")
    if signal_date is not None and bar_date <= signal_date:
        logger.warning(
            f"[paper] {symbol}: 当日の行が未取得（最後の行={bar_date} "
            f"シグナル日={signal_date}）のため約定スキップ（pending 据え置き）"
        )
        reason = f"当日の行が未取得（最後の行={bar_date} シグナル日={signal_date}）"
        return held_pos, bar_date, (so.HELD_NO_BAR, reason)
    # predicted_at を持たない注文（SL/TP・ルール・期限の手じまい）と、何日か据え置かれた
    # 注文も、今日（JST）の行でだけ約定させる。東証の休みの日は最後の行が前の営業日になる（#805）
    if bar_date < today:
        logger.warning(
            f"[paper] {symbol}: 今日の行が未取得（最後の行={bar_date} "
            f"今日={today}）のため約定スキップ（pending 据え置き）"
        )
        reason = f"今日の行が未取得（最後の行={bar_date} 今日={today}）"
        return held_pos, bar_date, (so.HELD_NO_BAR, reason)
    # 引けの後に出た注文（遅れた 9:05 の約定が 16:30 のルールの発注の後に走ったときなど）を、
    # 注文より前の始値で約定させない。翌営業日の足で約定させる。us は東証の引けで区切らない
    if market != "us" and created_after_bar_close(created_at, bar_date):
        logger.warning(
            f"[paper] {symbol}: 注文が足の日の引けの後（created_at={created_at}、"
            f"足={bar_date}）のため約定スキップ（pending 据え置き）"
        )
        reason = f"注文が足の日の引けの後（足={bar_date}）"
        return held_pos, bar_date, (so.HELD_AFTER_CLOSE, reason)
    return held_pos, bar_date, None
