"""倍率ごとの最悪の1日と最悪の5営業日の騰落（regime_tail_returns）のテスト（#3221）。

手で作った曲線で値を確かめ、結果の鍵が regime と regime_atr_stop の曲線から作られること、
表の列が書く側の行の鍵とそろうこと、鍵の無い古い結果で列だけの空の表になることを確かめる。
取得は差し替え、外へ取りに行かない。
"""

import pandas as pd
import pytest
from tests.unit.test_index_strategies_report_curves import (
    _END,
    _PARAMS,
    _START,
    _fetch,
    _plain,
    _stopped,
)

from src.backtest.index_strategies_report import (
    LEVERAGE_SWEEP,
    build_index_strategies_report,
    tail_returns,
)
from src.reporting import index_strategies_summary as reader


def _curve(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)))


def test_tail_returns_on_hand_made_curve():
    # 日々の騰落: -0.1, +0.0556, -0.0526, -0.0556, +0.0353, +0.1364, -0.02
    # 5営業日の騰落: 0.88/1.0-1=-0.12, 1.0/0.9-1=+0.111, 0.98/0.95-1=+0.0316
    curve = _curve([1.0, 0.9, 0.95, 0.9, 0.85, 0.88, 1.0, 0.98])

    result = tail_returns(curve)

    assert result["worst_day"] == pytest.approx(-0.1)
    assert result["worst_day_date"] == "2024-01-02"
    assert result["worst_5day"] == pytest.approx(-0.12)


def test_tail_returns_short_curve_gives_none():
    result = tail_returns(_curve([1.0, 0.9, 0.95]))

    assert result["worst_day"] == pytest.approx(-0.1)
    assert result["worst_day_date"] == "2024-01-02"
    assert result["worst_5day"] is None
    assert tail_returns(_curve([1.0])) == {
        "worst_day": None,
        "worst_day_date": None,
        "worst_5day": None,
    }


@pytest.fixture(scope="module", name="report")
def _report() -> dict:
    return build_index_strategies_report(_fetch, _START, _END, _PARAMS)


def test_report_tail_returns_use_same_curves(report):
    expected = [
        {
            "leverage": leverage,
            "regime": tail_returns(_plain(leverage)),
            "regime_atr_stop": tail_returns(_stopped(leverage)),
        }
        for leverage in LEVERAGE_SWEEP
    ]

    assert report["regime_tail_returns"] == expected


def test_tail_columns_match_writer_rows(report):
    rows = report["regime_tail_returns"]
    assert rows
    for row in rows:
        assert "leverage" in row
        for variant in reader.LEVERAGE_VARIANTS:
            assert set(reader.TAIL_KEYS) == set(row[variant])

    table = reader.build_tail_table(report)
    assert list(table.columns) == list(reader.TAIL_COLUMNS)
    assert len(table) == len(LEVERAGE_SWEEP)
    first = rows[0]
    assert table.iloc[0]["regime_worst_day"] == first["regime"]["worst_day"]
    assert table.iloc[0]["regime_atr_stop_worst_5day"] == first["regime_atr_stop"]["worst_5day"]


def test_tail_table_is_empty_with_columns_for_old_report():
    table = reader.build_tail_table({"strategies": {}})

    assert table.empty
    assert list(table.columns) == list(reader.TAIL_COLUMNS)


def test_tail_table_is_last_builder():
    assert list(reader.TABLE_BUILDERS)[-2:] == ["tail", "stop_exits"]
