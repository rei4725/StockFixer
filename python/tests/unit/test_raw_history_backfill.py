"""窓より前の日足を1回だけ埋め戻す道のテスト（#2370）。yfinance は差し替える。"""

from datetime import timedelta
from unittest.mock import MagicMock, patch

import pandas as pd

from src.market_data import history_backfill as hb

WINDOW_START = "2021-12-01"


def _bars(start: str, end: str) -> pd.DataFrame:
    idx = pd.bdate_range(start, end)
    return pd.DataFrame(
        {"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 100},
        index=idx,
    )


def _run(db_before, fetched, tmp_path):
    fetch = MagicMock(return_value=fetched)
    load = MagicMock(return_value=db_before)
    with patch.object(hb, "get_data_dir", return_value=str(tmp_path)):
        out = hb.backfill_old_bars("us", "AAPL", "AAPL", WINDOW_START, None, fetch, load)
    return out, fetch


def test_shallow_db_backfills_bars_three_years_before_window(tmp_path):
    db_before = _bars("2021-03-22", "2021-11-30")
    fetched = _bars("2016-12-01", "2021-03-22")
    out, fetch = _run(db_before, fetched, tmp_path)
    assert fetch.call_count == 1
    head = pd.Timestamp(WINDOW_START)
    assert out.index.min() <= head - timedelta(days=3 * 365)
    # DB の最古の足と同じ日以後は返さない（上書きしない）
    assert out.index.max() < pd.Timestamp("2021-03-22")


def test_backfill_runs_only_once_per_symbol(tmp_path):
    db_before = _bars("2021-03-22", "2021-11-30")
    _, fetch1 = _run(db_before, pd.DataFrame(), tmp_path)
    out, fetch2 = _run(db_before, _bars("2016-12-01", "2021-03-19"), tmp_path)
    assert fetch1.call_count == 1
    assert fetch2.call_count == 0
    assert out is None


def test_deep_db_does_not_fetch(tmp_path):
    out, fetch = _run(
        _bars("2017-01-02", "2021-11-30"), _bars("2016-12-01", "2017-01-01"), tmp_path
    )
    assert fetch.call_count == 0
    assert out is None


def test_no_bars_before_window_does_not_fetch(tmp_path):
    out, fetch = _run(pd.DataFrame(), _bars("2016-12-01", "2021-03-19"), tmp_path)
    assert fetch.call_count == 0
    assert out is None


def _run_on(day, db_before, fetch):
    # 控えの置き場は conftest がテストごとの一時フォルダへ向けている
    load = MagicMock(return_value=db_before)
    with patch.object(hb, "_today", return_value=day):
        return hb.backfill_old_bars("us", "AAPL", "AAPL", WINDOW_START, None, fetch, load)


def test_fetch_error_is_not_marked_done_and_retried_next_day():
    db_before = _bars("2021-03-22", "2021-11-30")
    failing = MagicMock(side_effect=ConnectionError("切れた"))
    assert _run_on("2026-12-06", db_before, failing) is None
    assert failing.call_count == 1
    assert "us/AAPL" not in hb._load_ledger()

    # 同じ日の2回目は取り直さない（毎回の取得の負荷にしない）
    same_day = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    assert _run_on("2026-12-06", db_before, same_day) is None
    assert same_day.call_count == 0

    # 翌日は取り直し、取れたら完了の印を書き、失敗の控えから消す
    next_day = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    out = _run_on("2026-12-07", db_before, next_day)
    assert next_day.call_count == 1
    assert out is not None and not out.empty
    assert "us/AAPL" in hb._load_ledger()
    assert "us/AAPL" not in hb._load_failed()

    # 完了して保存が通った後は取らない（保存が落ちて DB が浅いままなら取り直す。#3769）
    after = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    assert _run_on("2026-12-08", _bars("2016-12-01", "2021-11-30"), after) is None
    assert after.call_count == 0


def test_empty_fetch_is_not_marked_done_and_retried_next_day():
    db_before = _bars("2021-03-22", "2021-11-30")
    # yf_client は取れないとき例外を出さず空の DataFrame を返す（#2692）
    empty = MagicMock(return_value=pd.DataFrame())
    assert _run_on("2026-12-06", db_before, empty) is None
    assert empty.call_count == 1
    assert "us/AAPL" not in hb._load_ledger()

    # 同じ日の2回目は取り直さない
    same_day = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    assert _run_on("2026-12-06", db_before, same_day) is None
    assert same_day.call_count == 0

    # 翌日は取り直し、取れたら完了の印を書き、失敗と空の控えから消す
    next_day = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    out = _run_on("2026-12-07", db_before, next_day)
    assert next_day.call_count == 1
    assert out is not None and not out.empty
    assert "us/AAPL" in hb._load_ledger()
    assert "us/AAPL" not in hb._load_failed()
    assert "us/AAPL" not in hb._load_empty()


def test_none_fetch_is_not_marked_done():
    none = MagicMock(return_value=None)
    assert _run_on("2026-12-06", _bars("2021-03-22", "2021-11-30"), none) is None
    assert none.call_count == 1
    assert "us/AAPL" not in hb._load_ledger()


def test_repeated_empty_fetch_on_separate_days_is_marked_done_with_zero():
    db_before = _bars("2021-03-22", "2021-11-30")
    limit = hb.EMPTY_FETCH_LIMIT
    for i in range(limit):
        day = f"2026-12-{6 + i:02d}"
        assert "us/AAPL" not in hb._load_ledger()
        empty = MagicMock(return_value=pd.DataFrame())
        assert _run_on(day, db_before, empty) is None
        assert empty.call_count == 1
    assert hb._load_ledger()["us/AAPL"].endswith(" 0本")
    assert "us/AAPL" not in hb._load_failed()
    assert "us/AAPL" not in hb._load_empty()

    # 済みの後は毎日取り続けない
    after = MagicMock(return_value=pd.DataFrame())
    assert _run_on(f"2026-12-{6 + limit:02d}", db_before, after) is None
    assert after.call_count == 0


def test_fetched_bars_all_after_oldest_are_marked_done_at_once():
    # 取れたが DB の最古の足より前が無い（本当に古い足が無い）ときは1回で済みにする
    fetch = MagicMock(return_value=_bars("2021-03-22", "2021-04-30"))
    assert _run_on("2026-12-06", _bars("2021-03-22", "2021-11-30"), fetch) is None
    assert hb._load_ledger()["us/AAPL"].endswith(" 0本")


def test_old_ledger_entries_are_still_read_as_done():
    with open(hb._ledger_path(), "w", encoding="utf-8") as file:
        file.write('{"us/AAPL": "2016-12-02～2021-03-22 0本"}')
    fetch = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    out = _run_on("2026-12-06", _bars("2021-03-22", "2021-11-30"), fetch)
    assert fetch.call_count == 0
    assert out is None


def test_db_read_error_returns_none_without_fetch_or_ledger():
    load = MagicMock(side_effect=RuntimeError("DB が読めない"))
    fetch = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    out = hb.backfill_old_bars("us", "AAPL", "AAPL", WINDOW_START, None, fetch, load)
    assert out is None
    assert load.call_count == 1
    assert fetch.call_count == 0
    # 控えに書かない（次の日にまた見る）
    assert "us/AAPL" not in hb._load_ledger()
    assert "us/AAPL" not in hb._load_failed()


def test_data_source_is_used_instead_of_fetch_function():
    db_before = _bars("2021-03-22", "2021-11-30")
    source = MagicMock()
    source.get_stock_data.return_value = _bars("2016-12-01", "2021-03-26")
    fetch = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    load = MagicMock(return_value=db_before)
    with patch.object(hb, "_today", return_value="2026-12-06"):
        out = hb.backfill_old_bars("us", "AAPL", "AAPL.X", WINDOW_START, source, fetch, load)
    head = pd.Timestamp(WINDOW_START)
    start = (head - timedelta(days=hb.BACKFILL_DAYS)).strftime("%Y-%m-%d")
    source.get_stock_data.assert_called_once_with("AAPL", "us", start, "2021-03-22")
    assert fetch.call_count == 0
    # DB の最古の足の日（2021-03-22）より前だけを返す
    assert out is not None and not out.empty
    assert out.index.max() < pd.Timestamp("2021-03-22")
    assert "us/AAPL" in hb._load_ledger()


def test_data_source_error_is_not_raised_and_returns_none():
    source = MagicMock()
    source.get_stock_data.side_effect = ConnectionError("切れた")
    fetch = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    load = MagicMock(return_value=_bars("2021-03-22", "2021-11-30"))
    with patch.object(hb, "_today", return_value="2026-12-06"):
        out = hb.backfill_old_bars("us", "AAPL", "AAPL", WINDOW_START, source, fetch, load)
    assert out is None
    assert source.get_stock_data.call_count == 1
    assert fetch.call_count == 0
    assert "us/AAPL" not in hb._load_ledger()
    assert hb._load_failed()["us/AAPL"] == "2026-12-06"


def test_broken_ledger_json_is_read_as_empty_and_fetches():
    with open(hb._ledger_path(), "w", encoding="utf-8") as file:
        file.write('{"us/AAPL": ')
    assert hb._load_ledger() == {}
    fetch = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    out = _run_on("2026-12-06", _bars("2021-03-22", "2021-11-30"), fetch)
    assert fetch.call_count == 1
    assert out is not None and not out.empty
    assert "us/AAPL" in hb._load_ledger()


def _with_nan_rows(bars: pd.DataFrame, rows: list) -> pd.DataFrame:
    out = bars.copy()
    for i, col in rows:
        out.loc[out.index[i], col] = float("nan")
    return out


def test_nan_ohlc_rows_are_dropped_before_ledger_counts_bars():
    # 四本値の欠けた行は控えを書く前に落とし、控えの本数は落とした後の本数にする（#3054）
    db_before = _bars("2021-03-22", "2021-11-30")
    fetched = _with_nan_rows(_bars("2016-12-01", "2021-03-19"), [(3, "Close"), (10, "Open")])
    fetch = MagicMock(return_value=fetched)
    with patch("src.market_data.bar_close.logger") as bar_logger:
        out = _run_on("2026-12-06", db_before, fetch)
    assert out is not None
    assert len(out) == len(fetched) - 2
    assert not out[["Open", "High", "Low", "Close"]].isna().any().any()
    assert hb._load_ledger()["us/AAPL"].endswith(f" {len(fetched) - 2}本")
    # WARNING は埋め戻しの道に合う言い方にする（差分の道では取り直されない）
    message = bar_logger.warning.call_args[0][0]
    assert "us/AAPL" in message
    assert "差分で取り直す" not in message
    assert "埋め戻し" in message


def test_backfill_output_is_unchanged_by_second_nan_drop_in_pipeline():
    # pipeline.py の側でもう一度 drop_nan_ohlc_bars を当てても結果は変わらない
    from src.market_data.bar_close import drop_nan_ohlc_bars

    db_before = _bars("2021-03-22", "2021-11-30")
    fetched = _with_nan_rows(_bars("2016-12-01", "2021-03-19"), [(5, "Low")])
    out = _run_on("2026-12-06", db_before, MagicMock(return_value=fetched))
    with patch("src.market_data.bar_close.logger") as bar_logger:
        again = drop_nan_ohlc_bars(out, "us", "AAPL")
    pd.testing.assert_frame_equal(again, out)
    assert bar_logger.warning.call_count == 0


def test_all_nan_ohlc_rows_are_not_marked_done_and_retried_next_day():
    # 全部の行が欠けたときは済みにせず、取れなかったのと同じく翌日以後に取り直す（#3054）
    db_before = _bars("2021-03-22", "2021-11-30")
    all_nan = _bars("2016-12-01", "2021-03-19")
    all_nan[["Open", "High", "Low", "Close"]] = float("nan")
    first = MagicMock(return_value=all_nan)
    assert _run_on("2026-12-06", db_before, first) is None
    assert first.call_count == 1
    assert "us/AAPL" not in hb._load_ledger()
    assert hb._load_failed()["us/AAPL"] == "2026-12-06"

    # 翌日はもう一度取りに行き、そろった足が取れたら済みにする
    next_day = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    out = _run_on("2026-12-07", db_before, next_day)
    assert next_day.call_count == 1
    assert out is not None and not out.empty
    assert "us/AAPL" in hb._load_ledger()
    assert "us/AAPL" not in hb._load_empty()


def test_non_dict_ledger_is_read_as_empty_and_fetches():
    with open(hb._ledger_path(), "w", encoding="utf-8") as file:
        file.write('["us/AAPL"]')
    assert hb._load_ledger() == {}
    fetch = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    out = _run_on("2026-12-06", _bars("2021-03-22", "2021-11-30"), fetch)
    assert fetch.call_count == 1
    assert out is not None and not out.empty


def test_backfill_is_retried_when_save_failed_and_db_is_still_shallow():
    # #3769 取れた足の保存が例外を出したとき、DB の最古の足は取る前のまま。
    # 次の日の回は控えが済みでも取り直す
    db_before = _bars("2021-03-22", "2021-11-30")
    first = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    assert _run_on("2026-12-06", db_before, first) is not None
    second = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    out = _run_on("2026-12-07", db_before, second)
    assert second.call_count == 1
    assert out is not None and out.index.max() < pd.Timestamp("2021-03-22")


def test_backfill_after_pipeline_step_error_is_retried_next_run():
    # #3769 取得の後の工程が例外を出して足が捨てられた銘柄も、DB は浅いままなので取り直す。
    # 同じ日の次の回でも取り直す（--fetch-only の回の後の通常の回など）
    db_before = _bars("2021-03-22", "2021-11-30")
    first = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    _run_on("2026-12-06", db_before, first)
    second = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    _run_on("2026-12-06", db_before, second)
    assert second.call_count == 1


def test_backfill_is_not_retried_after_bars_were_saved():
    # #3769 保存が通れば DB の最古の足が前へ動くので、2回目は取らない
    first = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    _run_on("2026-12-06", _bars("2021-03-22", "2021-11-30"), first)
    second = MagicMock(return_value=_bars("2016-12-01", "2021-03-19"))
    # 保存の後も窓より3年前に届かない（取れた古い足が少ない）銘柄
    out = _run_on("2026-12-07", _bars("2020-06-01", "2021-11-30"), second)
    assert second.call_count == 0
    assert out is None
