"""
窓より前の日足を market_data_raw へ1回だけ埋め戻す（#2370）。

日々の取得の窓は「今から5年前」から始まり、DB には最初に取った日の5年前までの足しか無い。
週足・月足の指標を窓の前の足で暖める（#2363）には浅いため、窓の頭より3年以上前の足が
DB に無い銘柄だけ、窓の頭の5年前から DB の最古の足の前日までを1回だけ取る。
取ったかどうかは銘柄ごとに data/raw_history_backfill.json に控え、2回目からは取らない
（上場が浅く古い足が無い銘柄も毎日取り直さない）。取得が例外で失敗した銘柄は控えに書かず、
失敗した日（UTC）を data/raw_history_backfill_failed.json に残し、翌日以後に取り直す（#2682）。
取得の関数は一時の失敗でも例外を出さず空の足を返すことがあるため、取れた足が空（または None）の
ときも同じく失敗の控えに回し、空だった日の数を data/raw_history_backfill_empty.json に数える。
別の日に EMPTY_FETCH_LIMIT 回空だったら、本当に古い足が無いとみて「0本」で済みにする（#2692）。
四本値の欠けた行は控えを書く前に落とし、控えの本数は落とした後の本数にする。全部の行が
欠けたときは空の取得と同じく数え、済みにせず翌日以後に取り直す（#3054）。
足を返した銘柄は、そのときの DB の最古の足を data/raw_history_backfill_unsaved.json に控え、
次の回に最古の足が前へ動いていなければ（保存か後の工程が落ちた）済みの控えがあっても取り直す（#3769）。
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

import pandas as pd

from src.market_data.bar_close import drop_nan_ohlc_bars
from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_data_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 窓の頭から遡って取る日数と、これより浅ければ埋め戻す日数
BACKFILL_DAYS = 5 * 365
MIN_DEPTH_DAYS = 3 * 365
# 別の日にこの回数だけ取得が空なら、一時の失敗ではなく古い足が無いとみて済みにする
EMPTY_FETCH_LIMIT = 3

_LEDGER_NAME = "raw_history_backfill.json"
_FAILED_NAME = "raw_history_backfill_failed.json"
_EMPTY_NAME = "raw_history_backfill_empty.json"
# 返した古い足の保存を待つ銘柄と、返したときの DB の最古の足（#3769）
_UNSAVED_NAME = "raw_history_backfill_unsaved.json"
# 埋め戻しの古い足は差分の道で取り直されない。一部の欠けは済みの控えのまま取り直さず、
# 全部の行が欠けたときだけ済みにせず翌日以後に取り直す（#3054）
_NAN_RETRY_NOTE = "埋め戻しの古い足。一部の欠けは取り直さず、全部欠けたら翌日以後に取り直す"
_lock = threading.Lock()


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _ledger_path() -> str:
    return os.path.join(get_data_dir(), _LEDGER_NAME)


def _failed_path() -> str:
    # 控えと同じ置き場に置く（控えの置き場を差し替えると、失敗の控えも一緒に動く）
    return os.path.join(os.path.dirname(_ledger_path()), _FAILED_NAME)


def _empty_path() -> str:
    return os.path.join(os.path.dirname(_ledger_path()), _EMPTY_NAME)


def _load_empty() -> dict:
    return _load_json(_empty_path())


def _load_ledger() -> dict:
    return _load_json(_ledger_path())


def _load_failed() -> dict:
    return _load_json(_failed_path())


def _load_json(path: str) -> dict:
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
        failed = _load_failed()
        if key in failed:
            del failed[key]
            _save_failed(failed, key)
        empty = _load_empty()
        if key in empty:
            del empty[key]
            _save_json(_empty_path(), empty, key)
        # 取り直しで足が0本なら保存を待つものは無い。足を返すときは呼び出し元が控え直す（#3769）
        unsaved = _load_json(_unsaved_path())
        if key in unsaved:
            del unsaved[key]
            _save_json(_unsaved_path(), unsaved, key)


def _mark_failed(key: str, day: str) -> None:
    with _lock:
        failed = _load_failed()
        failed[key] = day
        _save_failed(failed, key)


def _count_empty(key: str, day: str) -> int:
    """取得が空だった日を失敗の控えに書き、空だった日の数を1つ足して返す。"""
    with _lock:
        failed = _load_failed()
        failed[key] = day
        _save_failed(failed, key)
        empty = _load_empty()
        prev = empty.get(key)
        count = (prev if isinstance(prev, int) else 0) + 1
        empty[key] = count
        _save_json(_empty_path(), empty, key)
        return count


def _save_failed(failed: dict, key: str) -> None:
    _save_json(_failed_path(), failed, key)


def _save_json(path: str, data: dict, key: str) -> None:
    try:
        write_json_atomic(path, data)
    except Exception as e:
        logger.error(f"埋め戻しの失敗の控えの保存に失敗: {key}: {path}: {e}", exc_info=True)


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
    today = _today()
    with _lock:
        if key in _load_ledger() and not _still_unsaved(key, oldest):
            return None
        # 取得が例外で失敗した日と同じ日は取り直さない（翌日以後に取り直す）
        if _load_failed().get(key) == today:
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
        logger.error(f"窓より前の足の取得に失敗（翌日以後に取り直す）: {key}: {e}", exc_info=True)
        _mark_failed(key, today)
        return None
    if bars is None or bars.empty:
        # 一時の失敗でも空が返る。別の日に決めた回数だけ空なら古い足が無いとみて済みにする
        count = _count_empty(key, today)
        if count < EMPTY_FETCH_LIMIT:
            logger.warning(
                f"窓より前の足の取得が空（翌日以後に取り直す {count}/{EMPTY_FETCH_LIMIT}）: {key}"
            )
            return None
    if bars is not None and not bars.empty and isinstance(bars.index, pd.DatetimeIndex):
        days = bars.index.tz_localize(None) if bars.index.tz is not None else bars.index
        bars = bars[days.normalize() < oldest.normalize()]
        # 四本値の欠けた行は控えを書く前に落とし、控えの本数を落とした後の本数にする（#3054）
        had_bars = not bars.empty
        bars = drop_nan_ohlc_bars(bars, market, symbol, retry_note=_NAN_RETRY_NOTE)
        if had_bars and (bars is None or bars.empty):
            # 全部の行が欠けたときは取れなかったのと同じく済みにせず、翌日以後に取り直す
            count = _count_empty(key, today)
            if count < EMPTY_FETCH_LIMIT:
                logger.warning(
                    "窓より前の足が全部四本値の欠けた行"
                    f"（翌日以後に取り直す {count}/{EMPTY_FETCH_LIMIT}）: {key}"
                )
                return None
    else:
        bars = None
    got = 0 if bars is None else len(bars)
    _mark_done(key, f"{fetch_start}～{fetch_end} {got}本")
    if not got:
        logger.info(f"埋め戻す古い足が無かった: {key}")
        return None
    # 保存は呼び出し元が後で行う。保存が落ちたら DB の最古の足は動かないので、次の回に取り直す（#3769）
    _mark_unsaved(key, oldest)
    return bars


def _still_unsaved(key: str, oldest: pd.Timestamp) -> bool:
    """済みの控えのある銘柄の古い足が、まだ DB に入っていないかを返す（_lock の中で呼ぶ）。

    取った足を返したときの DB の最古の足を控え、今の最古の足がそれより前へ動いていなければ
    保存が落ちた（後の工程が落ちて保存されなかった・--fetch-only で保存しなかった）とみる。
    """
    unsaved = _load_json(_unsaved_path())
    noted = unsaved.get(key)
    if not isinstance(noted, str):
        return False
    try:
        still = oldest.normalize() >= pd.Timestamp(noted).normalize()
    except (TypeError, ValueError):
        logger.error(f"埋め戻しの保存待ちの控えが読めない: {key}: {noted}", exc_info=True)
        still = False
    if still:
        logger.warning(f"埋め戻した古い足が DB に無い（取り直す）: {key}（最古の足 {noted}）")
        return True
    del unsaved[key]
    _save_json(_unsaved_path(), unsaved, key)
    return False


def _unsaved_path() -> str:
    return os.path.join(os.path.dirname(_ledger_path()), _UNSAVED_NAME)


def _mark_unsaved(key: str, oldest: pd.Timestamp) -> None:
    with _lock:
        unsaved = _load_json(_unsaved_path())
        unsaved[key] = oldest.strftime("%Y-%m-%d")
        _save_json(_unsaved_path(), unsaved, key)
