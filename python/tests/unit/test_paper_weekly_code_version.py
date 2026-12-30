"""紙の週の成績の行に書く、計算したコードの版のテスト（#3936）。週のファイルは tmp_path に書く。"""

import copy
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from tests.unit.test_paper_weekly_allocation_core import _core as _allocation_core
from tests.unit.test_paper_weekly_regime_core import _closes, _fetcher, _rows

import src.trading.paper_equity as paper_equity
from src.reporting.paper_weekly_trend import (
    CUM_EXCESS_COLUMN,
    CUM_WEEKLY_COLUMN,
    build_paper_weekly_trend,
    format_paper_weekly_markdown,
)
from src.trading.paper_weekly_regime import CORE_SOURCE, CORE_SOURCE_KEY, build_regime_core_series

_REAL_COMPUTE = paper_equity.compute_weekly_results
_KEY = "code_version"
_OLD = "0123456789ab"
_NEW = "abcdef012345"
_W43 = date(2026, 10, 24)
_W44 = date(2026, 10, 31)


def _cv():
    from src.trading import paper_weekly_code_version

    return paper_weekly_code_version


def _compute(day, regime_core, allocation_core):
    return _REAL_COMPUTE(
        pd.DataFrame(),
        lambda m, s: None,
        1_000_000.0,
        day,
        _fetcher,
        benchmark_close_loader=_closes,
        regime_core=regime_core,
        allocation_core=allocation_core,
    )


class _Runner:
    """write_paper_weekly_results を、版と核が読めるかを選んで流し、計算した日を数える。"""

    def __init__(self, monkeypatch, output_dir):
        self._patch = monkeypatch
        self.dir = output_dir
        self.days = []
        self.regime = build_regime_core_series(_rows())
        self.allocation = _allocation_core()
        orders = pd.DataFrame([{"market": "jp", "symbol": "7203"}])
        monkeypatch.setattr(paper_equity, "_load_filled_orders", lambda: orders)
        monkeypatch.setattr(paper_equity, "load_cash_events", lambda raise_on_error: [])

        def fake_compute(orders, price_loader, balance, day, fetcher, **kwargs):
            self.days.append(day)
            return _compute(day, kwargs["regime_core"], kwargs["allocation_core"])

        monkeypatch.setattr(paper_equity, "compute_weekly_results", fake_compute)

    def __call__(self, as_of, version=None, readable=True):
        regime = self.regime if readable else None
        allocation = self.allocation if readable else None
        self._patch.setattr(paper_equity, "load_regime_core", lambda: regime)
        self._patch.setattr(paper_equity, "load_allocation_core", lambda port: allocation)
        if version is not None:
            self._patch.setattr(
                paper_equity, "paper_weekly_code_version", lambda: version, raising=False
            )
        self.days.clear()
        return paper_equity.write_paper_weekly_results(
            as_of, _fetcher, str(self.dir), market_data_port=object()
        )

    def path(self, week):
        return self.dir / f"{week}.json"

    def read(self, week):
        return json.loads(self.path(week).read_text(encoding="utf-8"))

    def edit(self, week, change):
        data = self.read(week)
        change(data)
        self.path(week).write_text(json.dumps(data), encoding="utf-8")
        return data


@pytest.fixture
def run(monkeypatch, tmp_path):
    return _Runner(monkeypatch, tmp_path)


def _rows_of(data):
    return {**data["markets"], "allocation": data["cores"]["allocation"]}


def _versions(data):
    return {name: row.get(_KEY) for name, row in _rows_of(data).items()}


def _drop_versions(data):
    for row in _rows_of(data).values():
        row.pop(_KEY, None)


# --- 版の測り方 ---


def test_version_is_12_hex_and_stable():
    cv = _cv()
    version = cv.paper_weekly_code_version()
    assert len(version) == 12
    int(version, 16)
    assert cv.paper_weekly_code_version() == version


def test_scope_is_all_paper_modules_and_allocation_equity():
    """paper_*.py を足して範囲に入れ忘れたら落ちる（版のモジュール自身は数字を変えないので除く）"""
    cv = _cv()
    python_dir = Path(cv.__file__).resolve().parents[2]
    modules = {f"src/trading/{p.name}" for p in (python_dir / "src/trading").glob("paper_*.py")}
    modules.remove("src/trading/paper_weekly_code_version.py")
    modules.add("src/trading/allocation_strategy/equity.py")
    assert set(cv.PAPER_WEEKLY_CODE_SCOPE) == modules


def test_version_changes_with_content_but_not_newline(tmp_path, monkeypatch):
    cv = _cv()
    target = tmp_path / "a.py"
    target.write_bytes(b"x = 1\n")
    monkeypatch.setattr(cv, "_PYTHON_DIR", tmp_path)
    monkeypatch.setattr(cv, "PAPER_WEEKLY_CODE_SCOPE", ("a.py",))
    before = cv.paper_weekly_code_version()
    target.write_bytes(b"x = 2\n")
    after = cv.paper_weekly_code_version()
    assert after != before
    target.write_bytes(b"x = 2\r\n")
    assert cv.paper_weekly_code_version() == after


# --- 週のファイルの行 ---


def test_new_week_rows_have_version_and_same_values(run):
    """jp・us・allocation の行に今の版が入り、版を除いた中身は純粋な計算の結果と同じ"""
    run(_W43)
    data = run.read("2026-W43")
    version = _cv().paper_weekly_code_version()
    assert _versions(data) == {"jp": version, "us": version, "allocation": version}
    _drop_versions(data)
    expected = _compute(_W43, run.regime, run.allocation)
    assert data == json.loads(json.dumps(expected))


def test_null_allocation_stays_null(run):
    """記録の前の週の allocation は null のまま（版だけの行を作らない）"""
    run(date(2026, 7, 25), _NEW)
    data = run.read("2026-W30")
    assert data["cores"] == {"allocation": None}
    assert data["markets"]["us"][_KEY] == _NEW


def test_week_is_written_with_unknown_when_version_cannot_be_measured(run, monkeypatch):
    """(c) 版が測れない回も unknown で週の成績を書く"""
    cv = _cv()
    monkeypatch.setattr(cv, "PAPER_WEEKLY_CODE_SCOPE", ("src/none.py",))
    assert run(_W43) is not None
    assert set(_versions(run.read("2026-W43")).values()) == {cv.UNKNOWN_VERSION}


@pytest.mark.parametrize("old", [_OLD, None])
@pytest.mark.parametrize("missing", [CORE_SOURCE_KEY, "benchmark_currency"])
def test_us_only_fill_keeps_other_rows_version(run, old, missing):
    """(a) us の行だけの埋め直しは us の版だけを変え、jp と allocation の行は版ごと残す"""
    run(_W43, _OLD)

    def change(data):
        if old is None:
            _drop_versions(data)
        del data["markets"]["us"][missing]

    before = run.edit("2026-W43", change)
    run(_W44, _NEW)
    after = run.read("2026-W43")
    assert _versions(after) == {"jp": old, "us": _NEW, "allocation": old}
    assert after["markets"]["us"][CORE_SOURCE_KEY] == CORE_SOURCE
    assert after["markets"]["jp"] == before["markets"]["jp"]
    assert after["cores"] == before["cores"]


@pytest.mark.parametrize("old", [_OLD, None])
def test_allocation_only_fill_keeps_market_rows_version(run, old):
    """(a) allocation の行だけの埋め直しは、jp と us の行を版ごと残す"""
    run(_W43, _OLD)

    def change(data):
        if old is None:
            _drop_versions(data)
        del data["cores"]

    before = run.edit("2026-W43", change)
    run(_W44, _NEW)
    after = run.read("2026-W43")
    assert _versions(after) == {"jp": old, "us": old, "allocation": _NEW}
    assert after["markets"] == before["markets"]


def test_unreadable_core_run_keeps_old_core_rows_version(run):
    """核が読めない回の書き直しは jp だけを今の版で書き、残した us と allocation は前の版のまま"""
    run(_W43, _OLD)
    before = run.read("2026-W43")
    run(_W43, _NEW, readable=False)
    after = run.read("2026-W43")
    assert _versions(after) == {"jp": _NEW, "us": _OLD, "allocation": _OLD}
    assert after["markets"]["us"] == before["markets"]["us"]
    assert after["cores"] == before["cores"]


@pytest.mark.parametrize("old", [_OLD, None])
def test_complete_week_is_not_recomputed_for_version(run, old):
    """(b) 欠けの無い週は、版が違っても無くても計算し直さず、ファイルも変わらない"""
    run(_W43, _OLD)
    if old is None:
        run.edit("2026-W43", _drop_versions)
    before = run.path("2026-W43").read_bytes()
    run(_W44, _NEW)
    assert run.path("2026-W43").read_bytes() == before
    assert run.days == [_W44]
    assert set(_versions(run.read("2026-W44")).values()) == {_NEW}


# --- 週の表 ---


def _reports():
    def row(weekly, excess):
        return {
            "weekly_return": weekly,
            "excess_return": excess,
            "excess_basis": "exposure_scaled",
            "benchmark_currency": "JPY",
        }

    return [
        {
            "week": week,
            "markets": {"us": row(weekly, excess)},
            "cores": {"allocation": row(weekly, excess)},
        }
        for week, weekly, excess in (
            ("2026-W43", 0.02, 0.01),
            ("2026-W44", -0.01, 0.02),
            ("2026-W45", 0.03, -0.01),
        )
    ]


def test_trend_has_version_column_and_same_cumulative():
    """(d) 版の列が benchmark_currency の次に出て、欄の無い週は空、累計は版で分けない"""
    old = _reports()
    new = copy.deepcopy(old)
    for report, version in zip(new[1:], (_OLD, _NEW)):
        for row in _rows_of(report).values():
            row[_KEY] = version

    df = build_paper_weekly_trend(new, include_cores=True)
    columns = list(df.columns)
    assert columns[columns.index("benchmark_currency") + 1] == _KEY
    for market in ("us", "allocation"):
        versions = df[df["market"] == market][_KEY].tolist()
        assert pd.isna(versions[0])
        assert versions[1:] == [_OLD, _NEW]

    us = df[df["market"] == "us"]
    assert us[CUM_WEEKLY_COLUMN].tolist()[-1] == pytest.approx(1.02 * 0.99 * 1.03 - 1)
    assert us[CUM_EXCESS_COLUMN].tolist()[-1] == pytest.approx(1.01 * 1.02 * 0.99 - 1)
    pd.testing.assert_frame_equal(
        df.drop(columns=_KEY),
        build_paper_weekly_trend(old, include_cores=True).drop(columns=_KEY),
    )

    lines = format_paper_weekly_markdown(us).splitlines()
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in lines[2:]]
    assert [c[header.index(_KEY)] for c in cells] == ["", _OLD, _NEW]
