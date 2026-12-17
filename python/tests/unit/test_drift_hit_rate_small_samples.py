"""Hit Rate の線の幅を件数の標本のぶれに合わせるテスト（#3524）。

幅 0.20 は20件の標本のぶれで決めたので、10〜19件の銘柄にそのまま当てると、
偶然の外れだけで線を越える銘柄が増える。版の境の後に全銘柄が同じ日に10件に
届いても、triggered_share が warn_share を越えないことを確かめる。
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.reporting.drift_thresholds import DriftThresholds, select_drifted_symbols

# 二項分布 B(10, 0.5) の期待の度数を780銘柄に割った表（合計780、中央値 0.50）
_BINOMIAL_10_COUNTS = [1, 8, 34, 91, 160, 192, 160, 91, 34, 8, 1]


def _all_ten_samples_table() -> pd.DataFrame:
    rows = []
    for hits, count in enumerate(_BINOMIAL_10_COUNTS):
        for i in range(count):
            rows.append((f"S{hits}_{i}", 0.01, hits / 10, 10))
    return pd.DataFrame(
        rows, columns=["symbol", "mean_abs_error", "direction_accuracy", "n_samples"]
    )


def test_table_is_780_symbols_with_median_half() -> None:
    table = _all_ten_samples_table()
    assert len(table) == 780
    assert table["direction_accuracy"].median() == pytest.approx(0.5)


def test_all_ten_samples_by_chance_does_not_reach_warn_share() -> None:
    """全銘柄が10件・中央値 0.50 の日に、偶然の外れだけで Warn の線を越えない。"""
    thresholds = DriftThresholds()
    sel = select_drifted_symbols(_all_ten_samples_table(), thresholds)
    assert sel.n_evaluated == 780
    assert sel.triggered_share < thresholds.warn_share
    # 10件では 2/10 以下だけが当たる（偶然の割合 約5.5%）
    assert sel.triggered_share <= 0.06
    assert set(sel.triggered["direction_accuracy"]) == {0.0, 0.1, 0.2}


def test_twenty_samples_keep_the_base_margin() -> None:
    """20件以上の銘柄の線は、今までどおり中央値 - 0.20。"""
    table = pd.DataFrame(
        [
            ("A", 0.01, 0.50, 20),
            ("B", 0.01, 0.50, 40),
            ("C", 0.01, 0.30, 20),
            ("D", 0.01, 0.31, 40),
            ("E", 0.01, 0.50, 20),
        ],
        columns=["symbol", "mean_abs_error", "direction_accuracy", "n_samples"],
    )
    sel = select_drifted_symbols(table, DriftThresholds())
    assert sel.hit_rate_threshold == pytest.approx(0.3)
    assert set(sel.triggered["symbol"]) == {"C"}


def test_small_sample_line_widens_with_sqrt_of_count() -> None:
    """10件の銘柄の線は 中央値 - 0.20 × sqrt(20 / 10)。その線の上下で分かれる。"""
    line = 0.5 - 0.20 * math.sqrt(2.0)
    table = pd.DataFrame(
        [
            ("A", 0.01, 0.50, 20),
            ("B", 0.01, 0.50, 20),
            ("C", 0.01, 0.50, 20),
            ("D", 0.01, 0.50, 20),
            ("E", 0.01, 0.50, 20),
            ("F", 0.01, 0.50, 20),
            ("G", 0.01, 0.50, 20),
            ("LOW", 0.01, line - 0.001, 10),
            ("HIGH", 0.01, line + 0.001, 10),
            # 20件なら線 0.30 の内側で当たる値でも、10件では当たらない
            ("MID", 0.01, 0.30, 10),
        ],
        columns=["symbol", "mean_abs_error", "direction_accuracy", "n_samples"],
    )
    sel = select_drifted_symbols(table, DriftThresholds())
    assert set(sel.triggered["symbol"]) == {"LOW"}


def test_small_sample_mae_is_still_judged() -> None:
    """MAE の判定は今までどおり最小サンプル数以上の銘柄に当てる。"""
    table = pd.DataFrame(
        [
            ("A", 0.01, 0.50, 10),
            ("B", 0.01, 0.50, 10),
            ("C", 0.05, 0.50, 10),
        ],
        columns=["symbol", "mean_abs_error", "direction_accuracy", "n_samples"],
    )
    sel = select_drifted_symbols(table, DriftThresholds())
    assert set(sel.triggered["symbol"]) == {"C"}
