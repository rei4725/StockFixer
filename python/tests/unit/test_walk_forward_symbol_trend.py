"""reporting/walk_forward_symbol_trend の銘柄ごとの表のテスト（#2292）。期待値は手で計算した値。

3回×3銘柄:
- us/A: -0.10, 0.05, -0.20 -> 直近は負が1回で、前の回の正で切れる
- us/B: 0.20, -0.10, -0.30 -> 負が2回続く
- jp/C: -0.30, error, （最後の回は欠け） -> error は飛ばして持ち越し、負が1回（#2828）
"""

import math

import pandas as pd
import pytest

from src.reporting.walk_forward_symbol_trend import (
    POSITIVE_COLUMNS,
    SYMBOL_COLUMNS,
    _losing_streak,
    build_positive_share,
    build_symbol_streaks,
    format_table_csv,
    format_table_markdown,
    load_positive_share,
    load_symbol_streaks,
)

_HEADER = "market,symbol,total_return,sharpe_ratio,error\n"
_RUN1 = _HEADER + "us,A,-0.10,-1.0,\nus,B,0.20,1.0,\njp,C,-0.30,-2.0,\n"
_RUN2 = _HEADER + "us,A,0.05,0.5,\nus,B,-0.10,-0.5,\njp,C,,,wf_df is empty\n"
_RUN3 = _HEADER + "us,A,-0.20,-2.0,\nus,B,-0.30,-1.5,\n"


@pytest.fixture
def report_dir(tmp_path):
    (tmp_path / "wf_summary_20261111_000000.csv").write_text(_RUN1, encoding="utf-8")
    (tmp_path / "wf_summary_20261118_000000.csv").write_text(_RUN2, encoding="utf-8-sig")
    (tmp_path / "wf_summary_20261125_000000.csv").write_text(_RUN3, encoding="utf-8")
    (tmp_path / "wf_comparison_20261125_000000.csv").write_text("x\n1\n", encoding="utf-8")
    return str(tmp_path)


def _row(df: pd.DataFrame, **keys: str) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for key, value in keys.items():
        mask &= df[key] == value
    matched = df[mask]
    assert len(matched) == 1
    return matched.iloc[0]


def test_symbol_streaks_columns_and_order(report_dir):
    df = load_symbol_streaks(report_dir, recent_n=2)
    assert tuple(df.columns) == SYMBOL_COLUMNS
    assert list(zip(df["market"], df["symbol"])) == [("jp", "C"), ("us", "A"), ("us", "B")]


def test_losing_streak_is_cut_by_positive_run(report_dir):
    df = load_symbol_streaks(report_dir, recent_n=2)
    assert _row(df, symbol="A")["losing_streak"] == 1
    assert _row(df, symbol="B")["losing_streak"] == 2


def test_error_run_is_skipped_for_streak_and_is_counted(report_dir):
    c = _row(load_symbol_streaks(report_dir, recent_n=2), symbol="C")
    # 新しい順に error, -0.30。error は数えずに飛ばし、前の負けを数える（#2828）
    assert c["losing_streak"] == 1
    assert c["n_errors"] == 1
    assert c["n_runs"] == 2


_NAN = float("nan")


@pytest.mark.parametrize(
    ("total_returns", "errors", "expected"),
    [
        # 新しい順。負け・error・負け -> error を飛ばして 2
        ([-0.1, _NAN, -0.2], [False, True, False], 2),
        # error だけ -> 0
        ([_NAN], [True], 0),
        ([_NAN, _NAN], [True, True], 0),
        # 負け・error・正 -> 正で切れて 1
        ([-0.1, _NAN, 0.3], [False, True, False], 1),
        # 負け・欠け・負け -> 欠けを飛ばして 2
        ([-0.1, _NAN, -0.2], [False, False, False], 2),
        # いちばん新しい回が error でも、前の負けを持ち越す
        ([_NAN, -0.1, -0.2, 0.0], [True, False, False, False], 2),
        # 0 の回で切れる
        ([-0.1, 0.0, -0.2], [False, False, False], 1),
        # error の行に値が残っていても数えない
        ([-0.1, -0.5, -0.2], [False, True, False], 2),
        ([], [], 0),
    ],
)
def test_losing_streak_skips_unmeasured_runs(total_returns, errors, expected):
    assert _losing_streak(total_returns, errors) == expected


def test_missing_run_symbol_uses_own_runs(report_dir):
    c = _row(load_symbol_streaks(report_dir, recent_n=2), symbol="C")
    assert c["first_run"] == "20261111_000000"
    assert c["last_run"] == "20261118_000000"
    # 直近2回は error の回と -0.30 の回で、平均に使えるのは1回だけ
    assert c["recent_n_valid"] == 1
    assert c["recent_total_return_mean"] == pytest.approx(-0.30)
    assert c["recent_sharpe_ratio_mean"] == pytest.approx(-2.0)


def test_recent_means(report_dir):
    df = load_symbol_streaks(report_dir, recent_n=2)
    a = _row(df, symbol="A")
    assert a["recent_n_valid"] == 2
    assert a["recent_total_return_mean"] == pytest.approx(-0.075)
    assert a["recent_sharpe_ratio_mean"] == pytest.approx(-0.75)
    b = _row(df, symbol="B")
    assert b["recent_total_return_mean"] == pytest.approx(-0.20)
    assert b["recent_sharpe_ratio_mean"] == pytest.approx(-1.0)
    assert b["n_runs"] == 3
    assert b["n_errors"] == 0


def test_recent_n_larger_than_runs_uses_all(report_dir):
    b = _row(load_symbol_streaks(report_dir, recent_n=10), symbol="B")
    assert b["recent_n_valid"] == 3
    assert b["recent_total_return_mean"] == pytest.approx(-0.20 / 3)


def test_recent_n_must_be_positive():
    with pytest.raises(ValueError):
        build_symbol_streaks([], recent_n=0)


def test_positive_share(report_dir):
    df = load_positive_share(report_dir)
    assert tuple(df.columns) == POSITIVE_COLUMNS
    assert list(zip(df["run"], df["market"])) == [
        ("20261111_000000", "ALL"),
        ("20261111_000000", "jp"),
        ("20261111_000000", "us"),
        ("20261118_000000", "ALL"),
        ("20261118_000000", "jp"),
        ("20261118_000000", "us"),
        ("20261125_000000", "ALL"),
        ("20261125_000000", "us"),
    ]
    first_all = _row(df, run="20261111_000000", market="ALL")
    assert (first_all["n_symbols"], first_all["n_valid"], first_all["n_positive"]) == (3, 3, 1)
    assert first_all["positive_rate"] == pytest.approx(1 / 3)
    # error の行は分母から除く
    second_all = _row(df, run="20261118_000000", market="ALL")
    assert (second_all["n_symbols"], second_all["n_valid"], second_all["n_positive"]) == (3, 2, 1)
    assert second_all["positive_rate"] == pytest.approx(0.5)
    second_jp = _row(df, run="20261118_000000", market="jp")
    assert second_jp["n_valid"] == 0
    assert math.isnan(second_jp["positive_rate"])
    last_us = _row(df, run="20261125_000000", market="us")
    assert last_us["positive_rate"] == pytest.approx(0.0)


def test_empty_inputs():
    assert build_symbol_streaks([]).empty
    assert tuple(build_symbol_streaks([]).columns) == SYMBOL_COLUMNS
    assert build_positive_share([]).empty
    assert format_table_markdown(build_positive_share([])) == "データなし"


def test_file_without_symbol_column_is_skipped_for_streaks():
    runs = [("20261111_000000", pd.DataFrame({"market": ["us"], "total_return": [0.1]}))]
    assert build_symbol_streaks(runs).empty
    assert _row(build_positive_share(runs), market="us")["n_positive"] == 1


def test_missing_dir_returns_empty(tmp_path):
    assert load_symbol_streaks(str(tmp_path / "nope")).empty
    assert load_positive_share(str(tmp_path / "nope")).empty


def test_format_markdown_and_csv(report_dir):
    df = load_positive_share(report_dir)
    md = format_table_markdown(df)
    lines = md.split("\n")
    assert lines[0] == "| " + " | ".join(POSITIVE_COLUMNS) + " |"
    assert "| 20261118_000000 | jp | 1 | 0 | 0 | null |" in lines
    csv = format_table_csv(df)
    assert csv.splitlines()[0] == ",".join(POSITIVE_COLUMNS)
    assert "20261118_000000,jp,1,0,0,null" in csv.splitlines()
