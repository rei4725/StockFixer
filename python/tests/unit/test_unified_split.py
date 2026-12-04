"""unified_split の、NaT の行を先頭に置いて切れ目をずらす枝と、学習が 1000 行に満たず分けない枝のテスト（#2586）。"""

import numpy as np
import pandas as pd

from src.prediction.unified_split import sort_by_date, split_train_val_by_date


def _nat_table() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """1日3行 × 665日の 1995 行と、日付の分からない 6 行の計 2001 行（並びは日付の順にしない）。

    X の "day" は日付の番号（0〜664）、NaT の行は -1 とする。
    """
    n_days = 665
    days = pd.date_range("2024-01-01", periods=n_days, freq="B")
    day_no = np.concatenate([np.full(6, -1.0), np.tile(np.arange(n_days, dtype=float), 3)])
    dates = pd.Series(
        list(pd.Series([pd.NaT] * 6, dtype="datetime64[ns]")) + list(np.tile(days, 3))
    )
    # 行の並びを入れ替え、NaT の行が元の先頭に無くても先頭へ集まることを見る
    order = np.random.default_rng(0).permutation(len(day_no))
    X = pd.DataFrame({"day": day_no[order]})
    y = pd.Series(np.arange(len(day_no), dtype=float)[order])
    return X, y, dates.iloc[order].reset_index(drop=True)


def test_sort_by_date_puts_nat_rows_first():
    """日付の分からない行は先頭に集まり、その後は日付の順に並ぶ。"""
    X, y, dates = _nat_table()

    X_s, y_s, day = sort_by_date(X, y, dates)

    assert day is not None
    assert day.iloc[:6].isna().all()
    assert day.iloc[6:].notna().all()
    assert day.iloc[6:].is_monotonic_increasing
    assert (X_s["day"].iloc[:6] == -1.0).all()
    assert list(X_s.index) == list(range(len(X)))
    assert list(y_s.index) == list(range(len(X)))


def test_split_shifts_cut_by_nat_rows_and_aligns_to_date_boundary():
    """NaT の行は学習の先頭に入り、切れ目は NaT を除いた日付の境にそろう。

    数え方（unified_split.py:42-46）:
    - n_val = max(int(2001 * 0.2), 500) = max(400, 500) = 500、n_train = 2001 - 500 = 1501
    - 並べた後、位置 0〜5 が NaT、日付 k の 3 行は位置 6+3k〜8+3k。
      位置 1501 は (1501-6)//3 = 498 で日付 498 の 2 行目、その日付の頭は位置 6+3*498 = 1500
    - n_nat = 6、day.iloc[6:] の中で日付 498 の searchsorted(left) は 3*498 = 1494、
      n_train = 6 + 1494 = 1500（NaT 6 行と日付 0〜497 の 498 日 × 3 = 1494 行）
    - 検証は日付 498〜664 の 167 日 × 3 = 501 行
    """
    X, y, dates = _nat_table()
    X, y, day = sort_by_date(X, y, dates)

    X_train, y_train, eval_set = split_train_val_by_date(X, y, day)

    assert eval_set is not None
    X_val, y_val = eval_set[0]
    assert len(X_train) == len(y_train) == 1500
    assert len(X_val) == len(y_val) == 501
    assert (X_train["day"].iloc[:6] == -1.0).all()
    assert (X_train["day"] == -1.0).sum() == 6
    assert (X_val["day"] == -1.0).sum() == 0
    assert X_train["day"].max() == 497.0
    assert X_val["day"].min() == 498.0
    assert not set(X_train["day"]) & set(X_val["day"])


def test_split_returns_unsplit_when_train_below_1000_rows():
    """日付つき 1499 行は、n_train = 1499 - 500 = 999 で 1000 行に満たず分けない。"""
    n = 1499
    X = pd.DataFrame({"v": np.arange(n, dtype=float)})
    y = pd.Series(np.arange(n, dtype=float))
    dates = pd.Series(pd.date_range("2020-01-01", periods=n, freq="D"))
    X, y, day = sort_by_date(X, y, dates)

    X_out, y_out, eval_set = split_train_val_by_date(X, y, day)

    assert eval_set is None
    assert X_out is X
    assert y_out is y


def test_split_returns_unsplit_when_date_alignment_drops_train_below_1000():
    """1日 400 行 × 4日の 1600 行は、日付の境にそろえて 1000 行を割り分けない。

    n_val = max(int(1600 * 0.2), 500) = 500、n_train = 1100。
    位置 1100 は 3日目（位置 800〜1199）の途中で、その頭の位置 800 にそろい 800 < 1000。
    """
    days = pd.date_range("2024-01-01", periods=4, freq="B")
    dates = pd.Series(np.repeat(days, 400))
    X = pd.DataFrame({"v": np.arange(1600, dtype=float)})
    y = pd.Series(np.arange(1600, dtype=float))
    X, y, day = sort_by_date(X, y, dates)

    X_out, y_out, eval_set = split_train_val_by_date(X, y, day)

    assert eval_set is None
    assert X_out is X
    assert y_out is y
    assert len(X_out) == 1600
