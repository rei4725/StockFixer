"""据え置いた指値の SELL の、有効な日の引けた足がもう出ているはずかを見る（#3029）。

8:50 の取り消しの前の確かめは、有効な日の引けた足があるはずの注文でその足が足に無いとき、
届かないと読まずに判定できないとして飛ばす。前の日の引けの後に出た注文は有効な日が今日以後で、
引けた足がまだ無いのが正しい。
"""

from datetime import date, timedelta
from typing import Any

import pandas as pd

from src.domain.jp_market_holidays import is_jp_business_day
from src.domain.market_close import MARKET_CLOSE
from src.trading.brokers.paper.bar_timing import parse_predicted_date

_JST, _JP_CLOSE = MARKET_CLOSE["jp"][0].key, MARKET_CLOSE["jp"][1]


def held_bar_should_be_closed(predicted_at: Any, created_at: Any, today: date) -> bool:
    """注文が有効な最初の東証の営業日が今日より前なら True（その日の引けた足があるはず）。

    有効な日は、注文を出した日（引けの後に出たら次の日）とシグナルの次の日の遅い方から数えた
    最初の営業日である。東証の休みの日に出た注文は、次の営業日が有効な日になる。
    """
    if created_at is None:
        return False
    ts = pd.Timestamp(created_at)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")  # created_at の列は tz 無しの UTC
    created = ts.tz_convert(_JST)
    day = created.date()
    if created.time() >= _JP_CLOSE:
        day += timedelta(days=1)
    signal_date = parse_predicted_date(predicted_at)
    if signal_date is not None and day <= signal_date:
        day = signal_date + timedelta(days=1)
    while day < today and not is_jp_business_day(day):
        day += timedelta(days=1)
    return day < today
