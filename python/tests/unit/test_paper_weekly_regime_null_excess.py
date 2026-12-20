"""指数の取得に失敗した回に、核の us の週を null で上書きしないテスト（#3748）。"""

import json
from datetime import date

import pandas as pd
import pytest
from tests.unit.test_paper_weekly_regime_core import _closes, _fetcher
from tests.unit.test_paper_weekly_regime_rewrite_jpy import _old_us, _read, _rows, _week_file

from src.trading.paper_equity import compute_weekly_results
from src.trading.paper_weekly_regime import (
    BENCHMARK_CURRENCY_KEY,
    CORE_SOURCE,
    CORE_SOURCE_KEY,
    JPY,
    build_regime_core_series,
    fill_us_core_weeks,
    rewrite_us_core_weeks_in_jpy,
)


def _none_fetcher(ticker, start, end):
    return {"total_return": None, "start": start}


def _raising_fetcher(ticker, start, end):
    raise RuntimeError("yfinance down")


def _no_closes(ticker, start, end):
    raise RuntimeError("yfinance down")


def _compute(fetcher, close_loader=_closes):
    core = build_regime_core_series(_rows())

    def compute(day):
        return compute_weekly_results(
            pd.DataFrame(),
            lambda m, s: None,
            1_000_000.0,
            day,
            fetcher,
            benchmark_close_loader=close_loader,
            regime_core=core,
        )

    return compute


_FAILING = [_none_fetcher, _raising_fetcher]


def _unmarked_us():
    """約定の無い週を paper_orders から書いた、印の無い us の行。"""
    return {
        "exposure": 0.0,
        "benchmark_return": 0.01,
        "excess_return": 0.0,
        "benchmark_max_drawdown": -0.1,
        "benchmark_annualized_return": 0.2,
        "benchmark_calmar": 2.0,
    }


@pytest.mark.parametrize("fetcher", _FAILING)
def test_fill_skips_week_when_benchmark_return_missing(tmp_path, fetcher):
    """指数の騰落が取れない回は印の無い週を書き換えず、次に取れる回に核の値で埋まる"""
    path = _week_file(tmp_path, "2026-W43", "2026-10-23", _unmarked_us())
    before = path.read_text(encoding="utf-8")
    fill_us_core_weeks(str(tmp_path), _compute(fetcher))
    assert path.read_text(encoding="utf-8") == before
    assert CORE_SOURCE_KEY not in _read(path)["markets"]["us"]

    fill_us_core_weeks(str(tmp_path), _compute(_fetcher))
    us = _read(path)["markets"]["us"]
    assert us[CORE_SOURCE_KEY] == CORE_SOURCE
    assert us["exposure"] > 0
    assert us["excess_return"] is not None


@pytest.mark.parametrize("fetcher", _FAILING)
def test_rewrite_skips_week_when_benchmark_return_missing(tmp_path, fetcher):
    """指数の騰落が取れない回は核の週を書き換えず、次に取れる回に JPY で書き直される"""
    path = _week_file(tmp_path, "2026-W43", "2026-10-23", _old_us())
    before = path.read_text(encoding="utf-8")
    rewrite_us_core_weeks_in_jpy(str(tmp_path), _compute(fetcher))
    assert path.read_text(encoding="utf-8") == before
    assert BENCHMARK_CURRENCY_KEY not in _read(path)["markets"]["us"]

    rewrite_us_core_weeks_in_jpy(str(tmp_path), _compute(_fetcher))
    us = _read(path)["markets"]["us"]
    assert us[BENCHMARK_CURRENCY_KEY] == JPY
    assert us["excess_return"] is not None
    assert us["excess_return"] != -0.123


def test_fill_keeps_benchmark_drawdown_when_closes_missing(tmp_path):
    """終値だけ取れない回は、値のある benchmark_ の落ち込みの欄を null で消さない"""
    path = _week_file(tmp_path, "2026-W43", "2026-10-23", _unmarked_us())
    before = path.read_text(encoding="utf-8")
    fill_us_core_weeks(str(tmp_path), _compute(_fetcher, _no_closes))
    assert path.read_text(encoding="utf-8") == before
    assert _read(path)["markets"]["us"]["benchmark_max_drawdown"] == -0.1


def test_rewrite_keeps_benchmark_drawdown_when_closes_missing(tmp_path):
    """終値だけ取れない回は、核の週の benchmark_ の落ち込みの欄を null で消さない"""
    path = _week_file(tmp_path, "2026-W43", "2026-10-23", _old_us())
    before = path.read_text(encoding="utf-8")
    rewrite_us_core_weeks_in_jpy(str(tmp_path), _compute(_fetcher, _no_closes))
    assert path.read_text(encoding="utf-8") == before
    assert _read(path)["markets"]["us"]["benchmark_max_drawdown"] == -0.456


def test_rewrite_without_old_drawdown_is_written(tmp_path):
    """今の行に落ち込みの値が無ければ、終値の取れない回でも書き直す"""
    us = _old_us()
    del us["benchmark_max_drawdown"]
    path = _week_file(tmp_path, "2026-W43", "2026-10-23", us)
    rewrite_us_core_weeks_in_jpy(str(tmp_path), _compute(_fetcher, _no_closes))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["markets"]["us"][BENCHMARK_CURRENCY_KEY] == JPY
    assert data["end"] == date(2026, 10, 23).isoformat()
