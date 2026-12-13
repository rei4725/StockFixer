"""指数の流れの戦略の結果の読み込みと、表の欄が null・無いときの枝を留めるテスト（#3234）。"""

import json

import pandas as pd
import pytest

from src.reporting.index_strategies_summary import (
    LEVERAGE_COLUMNS,
    STAT_KEYS,
    STRATEGY_COLUMNS,
    YEARLY_COLUMNS,
    build_leverage_table,
    build_strategies_table,
    build_yearly_table,
    load_index_strategies_report,
)


def _stats(cagr, mdd, days, calmar):
    return {"cagr": cagr, "max_drawdown": mdd, "max_recovery_days": days, "calmar": calmar}


def test_load_report_returns_dict_as_is(tmp_path):
    report = {"as_of": "2026-12-05", "strategies": {"regime": _stats(0.1, 0.3, 10, 0.33)}}
    path = tmp_path / "2026-12-05.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    assert load_index_strategies_report(str(path)) == report


def test_load_report_list_raises_value_error(tmp_path):
    path = tmp_path / "2026-12-05.json"
    path.write_text(json.dumps([1, 2]), encoding="utf-8")

    with pytest.raises(ValueError):
        load_index_strategies_report(str(path))


def test_strategies_table_null_stats_keeps_row_with_blank_stats():
    report = {
        "strategies": {
            "allocation": None,
            "regime": _stats(0.12, 0.50, 1200, 0.24),
        },
        "max_drawdown_period": {
            "allocation": {"peak": "2000-03-10", "trough": "2002-10-09", "recovered": None},
        },
    }
    df = build_strategies_table(report)

    assert list(df.columns) == list(STRATEGY_COLUMNS)
    assert list(df["strategy"]) == ["allocation", "regime"]
    alloc = df.iloc[0]
    for key in STAT_KEYS:
        assert pd.isna(alloc[key])
    # 成績が null でも落ち込みの日付は読む
    assert alloc["peak"] == "2000-03-10"
    regime = df.iloc[1]
    assert regime["cagr"] == pytest.approx(0.12)
    assert regime["max_recovery_days"] == 1200


@pytest.mark.parametrize("atr_stop", ["missing", "null"])
def test_leverage_table_without_atr_stop_leaves_columns_blank(atr_stop):
    entry = {"leverage": 1.5, "regime": _stats(0.08, 0.30, 800, 0.2667)}
    if atr_stop == "null":
        entry["regime_atr_stop"] = None
    df = build_leverage_table({"regime_leverage_sweep": [entry]})

    assert list(df.columns) == list(LEVERAGE_COLUMNS)
    row = df.iloc[0]
    assert row["leverage"] == pytest.approx(1.5)
    assert row["regime_cagr"] == pytest.approx(0.08)
    assert row["regime_max_drawdown"] == pytest.approx(0.30)
    assert row["regime_calmar"] == pytest.approx(0.2667)
    assert row["regime_max_recovery_days"] == 800
    for col in LEVERAGE_COLUMNS:
        if col.startswith("regime_atr_stop_"):
            assert pd.isna(row[col])


def test_yearly_table_null_strategy_leaves_column_blank():
    report = {
        "yearly_returns": {
            "regime": None,
            "buy_and_hold_spy": {"2009": 0.26, "2008": -0.37},
        }
    }
    df = build_yearly_table(report)

    assert list(df.columns) == list(YEARLY_COLUMNS)
    assert list(df["year"]) == ["2008", "2009"]
    assert df["regime"].isna().all()
    assert df.iloc[0]["buy_and_hold_spy"] == pytest.approx(-0.37)
    assert df.iloc[1]["buy_and_hold_spy"] == pytest.approx(0.26)
