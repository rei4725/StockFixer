"""日次損失を数える時刻の幅（#941）"""

from datetime import datetime, time, timezone
from typing import Optional

from src.domain.business_days import previous_jp_business_day
from src.domain.market_close import MARKET_CLOSE

# 東証のタイムゾーンと大引け。表から読む（#2121）。
# 大引けより後の回（16:30 のルールの道）は当日の約定がそろっている（#2234）
_JST = MARKET_CLOSE["jp"][0]
_SAME_DAY_FROM_JST = MARKET_CLOSE["jp"][1]


def _utc_now() -> datetime:
    """今の時刻（UTC）を返す。テストで差し替える。"""
    return datetime.now(timezone.utc)


def daily_loss_window_start(now_utc: Optional[datetime] = None) -> datetime:
    """日次損失と連続損失を数え始める時刻を naive の UTC で返す。

    大引け（15:30 JST）より後の回（16:30 のルールの道）は、その日の約定がそろって
    いるので当日の 0:00 JST から数える。前の日の負けで翌日の夕方の回まで止めない
    （#2234）。大引けより前の回（8:50 の朝の判定）は前の営業日の 0:00 JST から数える。

    8:50 JST の朝の判定では JST の当日の約定がまだ無いので、前の営業日（月曜は金曜）
    の確定損失を数える。DB の CURRENT_DATE は UTC の日付で、月曜の朝は日曜を見て
    金曜の損失を数えなかった。DB の時刻は UTC で入っているので naive の UTC で比べる。
    営業日は土日と東証の休場日（祝日・年末年始）を除く。祝日の月曜の次の火曜は金曜を
    数える（#1050）。休場日の表に無い年は土日だけを除く。
    """
    if now_utc is None:
        now_utc = _utc_now()
    now_jst = now_utc.astimezone(_JST)
    if now_jst.time() >= _SAME_DAY_FROM_JST:
        start_day = now_jst.date()
    else:
        start_day = previous_jp_business_day(now_jst.date())
    start_jst = datetime.combine(start_day, time.min, tzinfo=_JST)
    return start_jst.astimezone(timezone.utc).replace(tzinfo=None)
