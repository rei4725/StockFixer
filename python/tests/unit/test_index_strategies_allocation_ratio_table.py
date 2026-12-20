"""allocation の TQQQ の割合ごとの成績（allocation_ratio_sweep）の表のテスト（#3711）。

行の値は手で決めた値で、表がその値を並び・値を変えずに列に出すことを確かめる。
"""

from src.reporting.index_strategies_summary import (
    ALLOCATION_RATIO_COLUMNS,
    TABLE_BUILDERS,
    build_allocation_ratio_table,
    build_index_strategies_table,
    format_index_strategies_markdown,
)

_SWEEP = [
    {
        "lev_ratio": 0.3,
        "rebalance_days": 63,
        "max_drawdown": -0.512,
        "cagr": 0.181,
        "calmar": 0.354,
        "max_recovery_days": 700,
    },
    {
        "lev_ratio": 0.5,
        "rebalance_days": 63,
        "max_drawdown": -0.734,
        "cagr": 0.243,
        "calmar": 0.331,
        "max_recovery_days": None,
    },
    {
        "lev_ratio": 0.9,
        "rebalance_days": 63,
        "max_drawdown": -0.987,
        "cagr": 0.205,
        "calmar": 0.208,
        "max_recovery_days": 2100,
    },
]


def test_columns_order():
    assert list(ALLOCATION_RATIO_COLUMNS) == [
        "lev_ratio",
        "rebalance_days",
        "cagr",
        "max_drawdown",
        "calmar",
        "max_recovery_days",
    ]


def test_rows_keep_order_and_values():
    table = build_allocation_ratio_table({"allocation_ratio_sweep": _SWEEP})

    assert list(table.columns) == list(ALLOCATION_RATIO_COLUMNS)
    assert len(table) == len(_SWEEP)
    for i, entry in enumerate(_SWEEP):
        for key in ALLOCATION_RATIO_COLUMNS:
            value = table.iloc[i][key]
            if entry[key] is None:
                assert value is None or value != value
            else:
                assert value == entry[key]


def test_empty_for_old_report():
    table = build_allocation_ratio_table({"as_of": "2026-12-19", "strategies": {}})

    assert table.empty
    assert list(table.columns) == list(ALLOCATION_RATIO_COLUMNS)


def test_registered_between_yearly_and_exposure():
    names = list(TABLE_BUILDERS)
    assert names.index("allocation_ratio") == names.index("yearly") + 1
    assert names.index("exposure") == names.index("allocation_ratio") + 1
    table = build_index_strategies_table({"allocation_ratio_sweep": _SWEEP}, "allocation_ratio")
    assert list(table["lev_ratio"]) == [0.3, 0.5, 0.9]


def test_markdown_shows_rows():
    text = format_index_strategies_markdown(
        build_allocation_ratio_table({"allocation_ratio_sweep": _SWEEP})
    )

    assert "lev_ratio" in text
    assert "-0.987" in text
