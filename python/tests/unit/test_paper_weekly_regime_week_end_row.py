"""週の終わりの金曜に核の行が無い週を、木曜以前の行で測らないテスト（#3790）。

行の日は executed_at の UTC の日付。日次の回（月〜金 07:30 JST）の行は UTC の日〜木に、
週次の回（土 06:30 JST）の行は UTC の金曜に落ちる。週次の回を土曜 09:00 JST より後に補うと、
その行は UTC の土曜か日曜に落ちる。
"""

import json
import logging
from datetime import date, datetime

import pandas as pd
from tests.unit.test_paper_weekly_regime_core import _closes, _fetcher, _row

from src.trading.paper_equity import compute_weekly_results
from src.trading.paper_weekly_regime import (
    BENCHMARK_CURRENCY_KEY,
    CORE_SOURCE,
    CORE_SOURCE_KEY,
    JPY,
    build_regime_core_series,
    fill_us_core_weeks,
    regime_core_week,
    rewrite_us_core_weeks_in_jpy,
)

_LOGGER_NAME = "src.trading.paper_weekly_regime"


def _daily(row_id, day, equity, fx=150.0):
    when = datetime.fromisoformat(f"{day}T22:30:00")
    return _row(row_id, when, "noop", "daily_noop", 16, 700, fx, equity)


def _weekly(row_id, when, equity, fx):
    return _row(row_id, datetime.fromisoformat(when), "noop", "weekly_noop", 16, 700, fx, equity)


def _rows(late=True):
    """10-09 に建てて持ち続ける核の記録。

    W42（10-12〜10-16）の週次の回は late なら UTC の土曜 10-17 に、そうでなければ定時の
    UTC の金曜 10-16 に落ちる。W43 の週次の回は定時。W44 の週次の回は無い。
    """
    rows = [_row(1, datetime(2026, 10, 9, 21, 30), "entry", "regime_entry", 16, 700, 150, 1e6)]
    for i, day in enumerate(["2026-10-11", "2026-10-12", "2026-10-13", "2026-10-14"], start=2):
        rows.append(_daily(i, day, 1_000_000 + i * 1000))
    # 金曜 07:30 JST の日次の回の行（UTC の木曜。木曜の足の安値で測った値）
    rows.append(_daily(6, "2026-10-15", 1_005_000))
    week_end_row = "2026-10-17T03:00:00" if late else "2026-10-16T21:30:00"
    rows.append(_weekly(7, week_end_row, 1_020_000, 152.0))
    # 月曜 07:30 JST の日次の回の行（UTC の日曜。金曜の足の安値で測った値）
    rows.append(_daily(8, "2026-10-18", 1_008_000))
    for i, day in enumerate(["2026-10-19", "2026-10-20", "2026-10-21", "2026-10-22"], start=9):
        rows.append(_daily(i, day, 1_000_000 + i * 1000))
    rows.append(_weekly(13, "2026-10-23T21:30:00", 1_030_000, 151.0))
    for i, day in enumerate(
        ["2026-10-25", "2026-10-26", "2026-10-27", "2026-10-28", "2026-10-29"], start=14
    ):
        rows.append(_daily(i, day, 1_030_000 + i * 1000))
    rows.append(_daily(19, "2026-11-01", 1_060_000))
    return rows


def _compute(rows):
    core = build_regime_core_series(rows)

    def compute(day):
        return compute_weekly_results(
            pd.DataFrame(),
            lambda m, s: None,
            1_000_000.0,
            day,
            _fetcher,
            benchmark_close_loader=_closes,
            regime_core=core,
        )

    return compute


def _us(rows, as_of):
    return _compute(rows)(as_of)["markets"]["us"]


def test_late_weekly_row_is_used_as_week_end_value():
    """週次の行が UTC の土曜に落ちた週は、その行の値で週の騰落とドル円の騰落を測る"""
    us = _us(_rows(late=True), date(2026, 10, 18))
    # 木曜の行の 1,005,000 で測ると 0.005。週次の行の 1,020,000 で測る
    assert us["weekly_return"] == round(1_020_000 / 1_000_000 - 1, 6)
    assert us[BENCHMARK_CURRENCY_KEY] == JPY
    # 比べる指数も週次の行のドル円（152 / 150）で円に直す
    assert abs(us["benchmark_return"] - (1.01 * 152 / 150 - 1)) < 1e-9
    assert us["excess_return"] is not None


def test_late_weekly_row_is_base_of_next_week():
    """遅れた週次の行は次の週の前週の終わりの値にもなり、金曜の動きが次の週へ移らない"""
    us = _us(_rows(late=True), date(2026, 10, 24))
    assert us["weekly_return"] == round(1_030_000 / 1_020_000 - 1, 6)


def test_late_weekly_row_on_sunday_is_preferred_over_daily_row():
    """週次の行が UTC の日曜に落ち、同じ日に後から日次の行があっても週次の行の値を使う"""
    rows = [r for r in _rows(late=True) if r.id != 7]
    rows.append(_weekly(7, "2026-10-18T01:00:00", 1_020_000, 152.0))
    rows.sort(key=lambda r: r.id)
    us = _us(rows, date(2026, 10, 18))
    assert us["weekly_return"] == round(1_020_000 / 1_000_000 - 1, 6)


def test_on_time_weeks_are_unchanged():
    """定時の UTC の金曜に週次の行がある週は、その金曜の行どうしで測る（今までどおり）"""
    rows = _rows(late=False)
    assert _us(rows, date(2026, 10, 18))["weekly_return"] == round(1_020_000 / 1e6 - 1, 6)
    assert _us(rows, date(2026, 10, 24))["weekly_return"] == round(1_030_000 / 1_020_000 - 1, 6)


def test_week_without_week_end_row_is_null_with_warning(caplog):
    """金曜の行も土日の週次の行も無く持ち高のある週は、騰落と超過を null にして WARNING を出す"""
    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        us = _us(_rows(), date(2026, 10, 31))
    # 木曜 10-29 の行の値で測らない
    assert us["weekly_return"] is None
    assert us["excess_return"] is None
    assert us["excess_return_unscaled"] is None
    assert us[CORE_SOURCE_KEY] == CORE_SOURCE
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("2026-10-30" in r.getMessage() for r in warnings)


def test_flat_week_without_week_end_row_is_not_null():
    """前の行で持ち高が 0 の週は、金曜の行が無くても評価額が変わらないので null にしない"""
    rows = _rows()
    rows.append(
        _row(20, datetime(2026, 11, 2, 22, 30), "exit", "initial_stop", 0, 690, 150, 1_050_000)
    )
    core = build_regime_core_series(rows)
    week = regime_core_week(
        core, pd.Timestamp("2026-11-06"), pd.Timestamp("2026-11-09"), pd.Timestamp("2026-11-13")
    )
    assert week is not None
    assert week.weekly_return == 0


def test_weeks_before_record_start_are_unchanged():
    """記録の始まりより前の週は今までどおり載せず、遅れた最初の行を前の金曜へ寄せない"""
    assert _us(_rows(), date(2026, 10, 10))[CORE_SOURCE_KEY] is None
    # 最初の行が UTC の土曜の週次の建て
    rows = [_row(1, datetime(2026, 10, 10, 3, 0), "entry", "regime_entry", 16, 700, 150, 1e6)]
    rows.append(_daily(2, "2026-10-11", 1_001_000))
    core = build_regime_core_series(rows)
    assert core is not None
    assert core.equity.index.min() == pd.Timestamp("2026-10-10")
    assert _us(rows, date(2026, 10, 17))[CORE_SOURCE_KEY] is None


def _week_file(tmp_path, name, end, us):
    data = {
        "week": name,
        "start": end,
        "end": end,
        "markets": {"jp": {"exposure": 0.3}, "us": us},
    }
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _read_us(path):
    return json.loads(path.read_text(encoding="utf-8"))["markets"]["us"]


def test_null_week_is_not_restored_by_fill_or_rewrite(tmp_path):
    """null にした週は、fill_us_core_weeks と rewrite_us_core_weeks_in_jpy で木曜の値に戻らない"""
    compute = _compute(_rows())
    written = compute(date(2026, 10, 31))
    null_path = _week_file(tmp_path, "2026-W44", "2026-10-30", written["markets"]["us"])
    # 印の無い古い行も、印つきでドルの比べの古い行も、木曜の値で書き直さない
    unmarked = _week_file(tmp_path, "2026-W45", "2026-10-30", {"weekly_return": None})
    old_core = {"weekly_return": None, "excess_return": None, CORE_SOURCE_KEY: CORE_SOURCE}
    old_path = _week_file(tmp_path, "2026-W46", "2026-10-30", old_core)
    before = {p: p.read_text(encoding="utf-8") for p in (null_path, unmarked)}

    fill_us_core_weeks(str(tmp_path), compute)
    rewrite_us_core_weeks_in_jpy(str(tmp_path), compute)

    for path, text in before.items():
        assert path.read_text(encoding="utf-8") == text
    for path in (null_path, unmarked, old_path):
        assert _read_us(path)["weekly_return"] is None
    # 円に直せない週なので、書き直しは USD の印を足すだけで値は null のまま
    old_us = _read_us(old_path)
    assert old_us[BENCHMARK_CURRENCY_KEY] == "USD"
    assert old_us["excess_return"] is None


def test_fill_uses_late_weekly_row(tmp_path):
    """印の無い週を埋めるときも、遅れた週次の行の値で週の騰落を書く"""
    path = _week_file(tmp_path, "2026-W42", "2026-10-16", {"exposure": 0.0})
    fill_us_core_weeks(str(tmp_path), _compute(_rows(late=True)))
    us = _read_us(path)
    assert us[CORE_SOURCE_KEY] == CORE_SOURCE
    assert us["weekly_return"] == round(1_020_000 / 1_000_000 - 1, 6)
