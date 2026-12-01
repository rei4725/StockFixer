"""
窓より前の日足を market_data_raw へ1回だけ埋め戻す（#2370）。

日々の取得の窓は「今から5年前」から始まり、DB には最初に取った日の5年前までの足しか無い。
週足・月足の指標を窓の前の足で暖める（#2363）には浅いため、窓の頭より3年以上前の足が
DB に無い銘柄だけ、窓の頭の5年前から DB の最古の足の前日までを1回だけ取る。
取ったかどうかは銘柄ごとに data/raw_history_backfill.json に控え、2回目からは取らない
（上場が浅く古い足が無い銘柄も、取れなかった銘柄も、毎日取り直さない）。
"""

from __future__ import annotations

import json
import os
import threading
from datetime import timedelta
from typing import Callable, Optional

import pandas as pd

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_data_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 窓の頭から遡って取る日数と、これより浅ければ埋め戻す日数
BACKFILL_DAYS = 5 * 365
MIN_DEPTH_DAYS = 3 * 365

_LEDGER_NAME = "raw_history_backfill.json"
_lock = threading.Lock()


def _ledger_path() -> str:
    return os.path.join(get_data_dir(), _LEDGER_NAME)


def _load_ledger() -> dict:
    path = _ledger_path()
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logger.error(f"埋め戻しの控えの読み込みに失敗: {path}: {e}", exc_info=True)
        return {}


def _mark_done(key: str, note: str) -> None:
    with _lock:
        ledger = _load_ledger()
        ledger[key] = note
        try:
            write_json_atomic(_ledger_path(), ledger)
        except Exception as e:
            logger.error(f"埋め戻しの控えの保存に失敗: {key}: {e}", exc_info=True)


def backfill_old_bars(
    market: str,
    symbol: str,
    ticker: str,
    window_start: str,
    data_source,
    fetch_stock_data: Callable[[str, str, str, str], Optional[pd.DataFrame]],
    load_db_bars: Callable[..., Optional[pd.DataFrame]],
) -> Optional[pd.DataFrame]:
    """窓の頭より前の DB の足が3年に満たない銘柄だけ、古い足を1回だけ取って返す。

    Returns:
        DB の最古の足より前の足（保存は呼び出し元）。取らなかった・取れなかったときは None
    """
    key = f"{market}/{symbol}"
    head = pd.Timestamp(window_start)
    target = head - timedelta(days=BACKFILL_DAYS)
    try:
        before = load_db_bars(
            market,
            symbol,
            target.strftime("%Y-%m-%d"),
            (head - timedelta(days=1)).strftime("%Y-%m-%d"),
        )
    except Exception as e:
        logger.error(f"埋め戻しの前の DB の足の読み込みに失敗: {key}: {e}", exc_info=True)
        return None
    # 窓より前の足が DB に無い銘柄は、最初の全期間の取得の直後か上場が浅い。翌日に窓が進めば見る
    if before is None or before.empty or not isinstance(before.index, pd.DatetimeIndex):
        return None
    before_days = before.index.tz_localize(None) if before.index.tz is not None else before.index
    before_days = before_days[before_days.normalize() < head]
    if before_days.empty:
        return None
    oldest = before_days.min()
    if oldest.normalize() <= head - timedelta(days=MIN_DEPTH_DAYS):
        return None
    with _lock:
        if key in _load_ledger():
            return None
    fetch_start = target.strftime("%Y-%m-%d")
    fetch_end = oldest.strftime("%Y-%m-%d")
    logger.info(f"窓より前の足を1回だけ埋め戻す: {key}（{fetch_start}～{fetch_end}）")
    try:
        if data_source is not None:
            bars = data_source.get_stock_data(symbol, market, fetch_start, fetch_end)
        else:
            bars = fetch_stock_data(market, ticker, fetch_start, fetch_end)
    except Exception as e:
        logger.error(f"窓より前の足の取得に失敗: {key}: {e}", exc_info=True)
        bars = None
    if bars is not None and not bars.empty and isinstance(bars.index, pd.DatetimeIndex):
        days = bars.index.tz_localize(None) if bars.index.tz is not None else bars.index
        bars = bars[days.normalize() < oldest.normalize()]
    else:
        bars = None
    got = 0 if bars is None else len(bars)
    _mark_done(key, f"{fetch_start}～{fetch_end} {got}本")
    if not got:
        logger.info(f"埋め戻す古い足が無かった: {key}")
        return None
    return bars
