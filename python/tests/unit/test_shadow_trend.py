"""results/accuracy/shadow の週ごとの JSON を読む表のテスト（#1863）。"""

import json
import logging
import math

import pandas as pd
import pytest

from src.reporting import shadow_trend
from src.reporting.shadow_trend import (
    CONSTANT_STREAK,
    DIFF_COLUMN,
    NOT_WIN_STREAK,
    SHADOW_COLUMNS,
    SHADOW_ERROR_HEAD,
    build_shadow_trend,
    format_shadow_markdown,
    load_shadow_records,
    load_shadow_trend,
)


def _full(week, prod, chal, wins, constant, skipped=None):
    return {
        "week": week,
        "written_at": f"{week}T00:00:00+00:00",
        "window_days": 4,
        "production_hit_rate": prod,
        "challenger_hit_rate": chal,
        "production_sharpe": 0.5,
        "challenger_sharpe": 0.1,
        "n_production": 100,
        "n_challenger": 90,
        "challenger_wins": wins,
        "challenger_prediction_std": 1.18e-16 if constant else 0.02,
        "challenger_constant": constant,
        "gate_skipped_reason": skipped,
        "promoted": False,
        "retry_count": 1,
    }


def _write(dir_path, name, payload):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    (dir_path / f"{name}.json").write_text(text, encoding="utf-8")


@pytest.fixture
def shadow_dir(tmp_path):
    # 古い週（欄の欠けた記録）、勝った週、定数で飛ばした週が2つ、壊れたファイル、形の違う JSON
    _write(tmp_path, "2026-W42", {"week": "2026-W42", "promoted": False})
    _write(tmp_path, "2026-W43", _full("2026-W43", 0.40, 0.45, True, False))
    _write(tmp_path, "2026-W45", _full("2026-W45", 0.42, 0.38, False, True, "challenger_constant"))
    _write(tmp_path, "2026-W44", _full("2026-W44", 0.41, 0.39, False, False))
    _write(tmp_path, "2026-W46", _full("2026-W46", 0.396, 0.30, False, True, "challenger_constant"))
    _write(tmp_path, "2026-W47", "{not json")
    _write(tmp_path, "2026-W48", "[1, 2]")
    return tmp_path


def test_loads_only_readable_records(shadow_dir):
    records = load_shadow_records(str(shadow_dir))
    assert [r["week"] for r in records] == [
        "2026-W42",
        "2026-W43",
        "2026-W44",
        "2026-W45",
        "2026-W46",
    ]


def test_broken_and_non_dict_files_warn_with_same_text(shadow_dir, caplog):
    # 読み込みを read_json_reports に寄せても、警告の文とロガー名は変わらない（#2767）
    name = shadow_trend.logger.name
    with caplog.at_level(logging.WARNING, logger=name):
        load_shadow_records(str(shadow_dir))
    assert name == "src.reporting.shadow_trend"
    messages = [r.getMessage() for r in caplog.records if r.name == name]
    assert len(messages) == 2
    broken = shadow_dir / "2026-W47.json"
    assert messages[0].startswith(f"影の比べの JSON を読めず飛ばす: {broken} (")
    assert messages[1] == f"影の比べの JSON の形が違うため飛ばす: {shadow_dir / '2026-W48.json'}"


def test_week_falls_back_to_file_name(tmp_path):
    _write(tmp_path, "2026-W40", {"challenger_wins": True})
    assert load_shadow_records(str(tmp_path))[0]["week"] == "2026-W40"


def test_table_has_one_row_per_week_in_order(shadow_dir):
    df = load_shadow_trend(str(shadow_dir))
    assert list(df.columns) == SHADOW_COLUMNS
    assert list(df["week"]) == ["2026-W42", "2026-W43", "2026-W44", "2026-W45", "2026-W46"]
    w46 = df[df["week"] == "2026-W46"].iloc[0]
    assert w46["window_days"] == 4
    assert w46["production_hit_rate"] == pytest.approx(0.396)
    assert w46["gate_skipped_reason"] == "challenger_constant"
    assert w46["challenger_constant"] is True
    assert w46["challenger_prediction_std"] == pytest.approx(1.18e-16)


def test_diff_column_is_challenger_minus_production(shadow_dir):
    df = load_shadow_trend(str(shadow_dir))
    diffs = dict(zip(df["week"], df[DIFF_COLUMN]))
    assert math.isnan(diffs["2026-W42"])
    assert diffs["2026-W43"] == pytest.approx(0.05)
    assert diffs["2026-W44"] == pytest.approx(-0.02)
    assert diffs["2026-W46"] == pytest.approx(0.30 - 0.396)


def test_streaks_count_consecutive_weeks(shadow_dir):
    df = load_shadow_trend(str(shadow_dir))
    # W42 は欄の無い古い週で、続いた数は欠け（#2822）
    assert _streak_values(df, NOT_WIN_STREAK) == [None, 0, 1, 2, 3]
    assert _streak_values(df, CONSTANT_STREAK) == [None, 0, 0, 1, 2]


def test_missing_fields_are_empty_and_carry_streaks():
    # 欄の無い週は比べていない週として続いた数を欠けにし、次の週へ持ち越す（#2822）
    records = [
        _full("2026-W44", 0.4, 0.3, False, True),
        {"week": "2026-W45"},
        _full("2026-W46", 0.4, 0.3, False, True),
    ]
    df = build_shadow_trend(records)
    old = df.iloc[1]
    assert old["challenger_wins"] is None
    assert old["gate_skipped_reason"] is None
    assert math.isnan(old["production_hit_rate"])
    assert _streak_values(df, NOT_WIN_STREAK) == [1, None, 2]
    assert _streak_values(df, CONSTANT_STREAK) == [1, None, 2]


def _streak_values(df, column):
    return [None if pd.isna(v) else int(v) for v in df[column]]


def test_shadow_failed_week_carries_not_win_streak():
    # 影の比べが落ちた週（challenger_wins は None のまま）で 0 に戻さない（#2822）
    failed = {
        "week": "2026-W45",
        "shadow_evaluated": False,
        "shadow_failed": True,
        "challenger_constant": True,
    }
    records = [
        _full("2026-W44", 0.4, 0.3, False, True),
        failed,
        _full("2026-W46", 0.4, 0.3, False, True),
    ]
    df = build_shadow_trend(records)
    assert _streak_values(df, NOT_WIN_STREAK) == [1, None, 2]
    assert _streak_values(df, CONSTANT_STREAK) == [1, None, 2]


def test_zero_window_week_carries_not_win_streak():
    # 窓が0日の週は challenger_wins が false でも負けに数えない（#2822）
    empty = dict(_full("2026-W45", 0.4, 0.3, False, True), window_days=0)
    records = [
        _full("2026-W44", 0.4, 0.3, False, True),
        empty,
        _full("2026-W46", 0.4, 0.3, False, True),
    ]
    df = build_shadow_trend(records)
    assert _streak_values(df, NOT_WIN_STREAK) == [1, None, 2]
    assert _streak_values(df, CONSTANT_STREAK) == [1, None, 2]


def test_short_window_win_carries_not_win_streak():
    # 窓が短く判定を据え置いた週の勝ちで 0 に戻さない（#3540）
    short = dict(
        _full(
            "2026-W45",
            0.4,
            0.6,
            True,
            False,
            skipped="window_too_short: window_days_jp=2 < min_window_days=3 window_days=2",
        ),
        window_days=2,
    )
    records = [
        _full("2026-W44", 0.4, 0.3, False, False),
        short,
        _full("2026-W46", 0.4, 0.3, False, False),
    ]
    df = build_shadow_trend(records)
    assert _streak_values(df, NOT_WIN_STREAK) == [1, None, 2]
    assert _streak_values(df, CONSTANT_STREAK) == [0, None, 0]
    # 記録の欄の値は変えない
    assert df["challenger_wins"].tolist() == [False, True, False]


def test_markdown_leaves_carried_streak_blank():
    records = [_full("2026-W44", 0.4, 0.3, False, False), {"week": "2026-W45"}]
    lines = format_shadow_markdown(build_shadow_trend(records)).splitlines()
    header = [c.strip() for c in lines[0].split("|")[1:-1]]
    first = [c.strip() for c in lines[2].split("|")[1:-1]]
    second = [c.strip() for c in lines[3].split("|")[1:-1]]
    assert first[header.index(NOT_WIN_STREAK)] == "1"
    assert second[header.index(NOT_WIN_STREAK)] == ""


def test_wrong_types_are_empty():
    record = _full("2026-W46", "0.4", True, "no", 1)
    row = build_shadow_trend([record]).iloc[0]
    assert math.isnan(row["production_hit_rate"])
    assert math.isnan(row["challenger_hit_rate"])
    assert row["challenger_wins"] is None
    assert row["challenger_constant"] is None


def test_empty_dir_gives_empty_table(tmp_path):
    df = load_shadow_trend(str(tmp_path))
    assert df.empty
    assert list(df.columns) == SHADOW_COLUMNS
    assert format_shadow_markdown(df) == "データなし"


def test_markdown_leaves_missing_cells_blank(shadow_dir):
    text = format_shadow_markdown(load_shadow_trend(str(shadow_dir)))
    lines = text.splitlines()
    assert lines[0].startswith("| week | written_at |")
    assert len(lines) == 2 + 5
    w42 = lines[2].split("|")[1:-1]
    assert w42[0].strip() == "2026-W42"
    assert w42[1].strip() == ""
    assert "challenger_constant" in lines[-1]
    assert "1.18e-16" in lines[-1]


_OLD_COLUMNS = [
    "week",
    "written_at",
    "window_days",
    "production_hit_rate",
    "challenger_hit_rate",
    "hit_rate_diff",
    "production_sharpe",
    "challenger_sharpe",
    "n_production",
    "n_challenger",
    "challenger_wins",
    "challenger_not_win_streak",
    "challenger_prediction_std",
    "challenger_constant",
    "challenger_constant_streak",
    "gate_skipped_reason",
    "promoted",
    "retry_count",
]
_NEW_COLUMNS = [
    "shadow_evaluated",
    "shadow_failed",
    "gate_evaluated",
    "gate_failed",
    "fresh_challenger_count",
    "shadow_error",
    "production_daily_rank_corr",
    "challenger_daily_rank_corr",
    "win_rule",
    "challenger_trained_at",
    "production_changed_at",
    "eligible",
    "gate_reason",
    "production_daily_rank_corr_t",
    "production_daily_rank_corr_n_days",
    "challenger_daily_rank_corr_t",
    "challenger_daily_rank_corr_n_days",
]
_GATE_COLUMNS = ("challenger_trained_at", "production_changed_at", "eligible", "gate_reason")


@pytest.fixture
def status_dir(tmp_path):
    # 新しい欄のそろった週、欄の無い古い週、影の比べが長い文で落ちた週（#2061）
    full = _full("2026-W46", 0.4, 0.3, False, True, "challenger_constant")
    full.update(
        {
            "shadow_evaluated": True,
            "shadow_failed": False,
            "shadow_error": None,
            "fresh_challengers": ["lightgbm", "xgboost"],
            "gate_evaluated": False,
            "gate_failed": False,
            "production_daily_rank_corr": 0.05,
            "challenger_daily_rank_corr": -0.01,
            "win_rule": "daily_rank_corr_v1",
        }
    )
    _write(tmp_path, "2026-W46", full)
    _write(tmp_path, "2026-W45", _full("2026-W45", 0.4, 0.3, False, False))
    _write(
        tmp_path,
        "2026-W47",
        {
            "week": "2026-W47",
            "shadow_evaluated": False,
            "shadow_failed": True,
            "shadow_error": "E" * 500,
            "fresh_challengers": [],
            "gate_evaluated": False,
            "gate_failed": True,
            "gate_skipped_reason": "shadow_failed",
        },
    )
    return tmp_path


def test_new_columns_are_appended_after_old_order():
    assert SHADOW_COLUMNS[: len(_OLD_COLUMNS)] == _OLD_COLUMNS
    assert SHADOW_COLUMNS[len(_OLD_COLUMNS) :] == _NEW_COLUMNS


def test_status_columns_of_full_week(status_dir):
    df = load_shadow_trend(str(status_dir))
    assert list(df.columns) == SHADOW_COLUMNS
    row = df[df["week"] == "2026-W46"].iloc[0]
    assert row["shadow_evaluated"] is True
    assert row["shadow_failed"] is False
    assert row["gate_evaluated"] is False
    assert row["gate_failed"] is False
    assert row["fresh_challenger_count"] == 2
    assert row["shadow_error"] is None
    assert row["production_daily_rank_corr"] == pytest.approx(0.05)
    assert row["challenger_daily_rank_corr"] == pytest.approx(-0.01)
    assert row["win_rule"] == "daily_rank_corr_v1"
    assert row["gate_skipped_reason"] == "challenger_constant"


def test_status_columns_empty_for_old_week(status_dir):
    row = load_shadow_trend(str(status_dir)).iloc[0]
    assert row["week"] == "2026-W45"
    for column in ("shadow_evaluated", "shadow_failed", "gate_evaluated", "gate_failed"):
        assert row[column] is None
    assert math.isnan(row["fresh_challenger_count"])
    assert row["shadow_error"] is None
    assert math.isnan(row["production_daily_rank_corr"])
    assert math.isnan(row["challenger_daily_rank_corr"])
    assert row["win_rule"] is None


def test_long_shadow_error_is_cut(status_dir):
    row = load_shadow_trend(str(status_dir)).iloc[-1]
    assert row["shadow_failed"] is True
    assert row["gate_failed"] is True
    assert row["fresh_challenger_count"] == 0
    assert row["shadow_error"] == "E" * SHADOW_ERROR_HEAD
    assert SHADOW_ERROR_HEAD == 120


def test_wrong_types_of_status_fields_are_empty():
    record = {
        "week": "2026-W46",
        "shadow_failed": "yes",
        "fresh_challengers": "lightgbm",
        "shadow_error": 3,
        "challenger_daily_rank_corr": True,
    }
    row = build_shadow_trend([record]).iloc[0]
    assert row["shadow_failed"] is None
    assert math.isnan(row["fresh_challenger_count"])
    assert row["shadow_error"] is None
    assert math.isnan(row["challenger_daily_rank_corr"])


def test_gate_columns_of_full_week():
    # 4つの欄がそろった週（#2335）
    full = _full("2026-W48", 0.4, 0.3, False, False, "no_shadow_data")
    full.update(
        {
            "challenger_trained_at": "2026-11-29T18:00:00+00:00",
            "production_changed_at": "2026-11-23T13:35:00+00:00",
            "eligible": False,
            "reason": "R" * 500,
        }
    )
    df = build_shadow_trend([full])
    assert list(df.columns) == SHADOW_COLUMNS
    row = df.iloc[0]
    assert row["challenger_trained_at"] == "2026-11-29T18:00:00+00:00"
    assert row["production_changed_at"] == "2026-11-23T13:35:00+00:00"
    assert row["eligible"] is False
    assert row["gate_reason"] == "R" * SHADOW_ERROR_HEAD


def test_gate_columns_short_reason_and_true_eligible():
    record = {"week": "2026-W49", "eligible": True, "reason": "challenger wins"}
    row = build_shadow_trend([record]).iloc[0]
    assert row["eligible"] is True
    assert row["gate_reason"] == "challenger wins"


def test_gate_columns_empty_for_old_week(status_dir):
    df = load_shadow_trend(str(status_dir))
    for _, row in df.iterrows():
        for column in _GATE_COLUMNS:
            assert row[column] is None


def test_gate_columns_null_and_wrong_types_are_empty():
    record = {
        "week": "2026-W48",
        "challenger_trained_at": 3,
        "production_changed_at": None,
        "eligible": None,
        "reason": ["x"],
    }
    row = build_shadow_trend([record]).iloc[0]
    for column in _GATE_COLUMNS:
        assert row[column] is None


def test_markdown_shows_gate_columns():
    record = {"week": "2026-W48", "eligible": False, "reason": "no_shadow_data"}
    lines = format_shadow_markdown(build_shadow_trend([record])).splitlines()
    for column in _GATE_COLUMNS:
        assert column in lines[0]
    header = [c.strip() for c in lines[0].split("|")[1:-1]]
    cells = [c.strip() for c in lines[2].split("|")[1:-1]]
    assert cells[header.index("eligible")] == "False"
    assert cells[header.index("gate_reason")] == "no_shadow_data"


_RANK_T_COLUMNS = (
    "production_daily_rank_corr_t",
    "production_daily_rank_corr_n_days",
    "challenger_daily_rank_corr_t",
    "challenger_daily_rank_corr_n_days",
)


def test_rank_corr_t_columns_of_week_with_keys():
    # t と日数の鍵のある週（#2519 の後）と、鍵の無い古い週（#2704）
    new = _full("2026-W50", 0.4, 0.3, False, False)
    new.update(
        {
            "production_daily_rank_corr": 0.05,
            "challenger_daily_rank_corr": 0.02,
            "production_daily_rank_corr_t": 2.5,
            "production_daily_rank_corr_n_days": 20,
            "challenger_daily_rank_corr_t": -0.75,
            "challenger_daily_rank_corr_n_days": 18,
            "production_daily_rank_corr_by_market": {"jp": {"daily_rank_corr_t": 1.0}},
            # _full の window_days は 4 なので、t を残すには取引日の数が5日以上の記録にする（#3622）
            "production_daily_rank_corr_n_trading_days": 20,
            "challenger_daily_rank_corr_n_trading_days": 18,
        }
    )
    old = _full("2026-W49", 0.4, 0.3, False, False)
    old.update({"production_daily_rank_corr": 0.04, "challenger_daily_rank_corr": 0.01})
    df = build_shadow_trend([new, old])
    assert list(df.columns) == SHADOW_COLUMNS
    assert list(df.columns[-4:]) == list(_RANK_T_COLUMNS)
    old_row, new_row = df.iloc[0], df.iloc[1]
    assert new_row["production_daily_rank_corr_t"] == pytest.approx(2.5)
    assert new_row["production_daily_rank_corr_n_days"] == 20
    assert new_row["challenger_daily_rank_corr_t"] == pytest.approx(-0.75)
    assert new_row["challenger_daily_rank_corr_n_days"] == 18
    for column in _RANK_T_COLUMNS:
        assert math.isnan(old_row[column])
    assert old_row["production_daily_rank_corr"] == pytest.approx(0.04)


def test_rank_corr_t_columns_null_and_wrong_types_are_empty():
    record = {
        "week": "2026-W50",
        "production_daily_rank_corr_t": None,
        "production_daily_rank_corr_n_days": "20",
        "challenger_daily_rank_corr_t": True,
        "challenger_daily_rank_corr_n_days": float("nan"),
    }
    row = build_shadow_trend([record]).iloc[0]
    for column in _RANK_T_COLUMNS:
        assert math.isnan(row[column])


def test_markdown_leaves_rank_corr_t_blank_for_old_week():
    old = _full("2026-W49", 0.4, 0.3, False, False)
    new = dict(old, week="2026-W50", challenger_daily_rank_corr_t=1.25)
    new["challenger_daily_rank_corr_n_days"] = 19
    # _full の window_days は 4 なので、t を残すには取引日の数が5日以上の記録にする（#3622）
    new["challenger_daily_rank_corr_n_trading_days"] = 19
    lines = format_shadow_markdown(build_shadow_trend([old, new])).splitlines()
    header = [c.strip() for c in lines[0].split("|")[1:-1]]
    old_cells = [c.strip() for c in lines[2].split("|")[1:-1]]
    new_cells = [c.strip() for c in lines[3].split("|")[1:-1]]
    for column in _RANK_T_COLUMNS:
        assert old_cells[header.index(column)] == ""
    assert new_cells[header.index("challenger_daily_rank_corr_t")] == "1.25"
    assert new_cells[header.index("challenger_daily_rank_corr_n_days")] == "19"
    assert new_cells[header.index("production_daily_rank_corr_t")] == ""


def _w50_like(window_days=4, **extra):
    """#3510 の前に窓4日で書かれた W50 の形の週の記録。"""
    record = _full("2026-W50", 0.4, 0.3, False, False)
    record.update(
        {
            "window_days": window_days,
            "production_daily_rank_corr_t": 3.2,
            "production_daily_rank_corr_n_days": 8,
            "challenger_daily_rank_corr_t": 4.1,
            "challenger_daily_rank_corr_n_days": 8,
            "production_daily_rank_corr_by_market": {
                "jp": {"daily_rank_corr_t": 2.6, "daily_rank_corr_n_days": 4},
                "us": {"daily_rank_corr_t": 5.0, "daily_rank_corr_n_days": 4},
            },
            "challenger_daily_rank_corr_by_market": {
                "jp": {"daily_rank_corr_t": 36.47, "daily_rank_corr_n_days": 4},
                "us": {"daily_rank_corr_t": 2.2, "daily_rank_corr_n_days": 4},
            },
        }
    )
    record.update(extra)
    return record


def test_rank_corr_t_blank_for_w50_like_short_window_week():
    from src.reporting.shadow_trend import build_shadow_rank_corr_by_market

    record = _w50_like()
    row = build_shadow_trend([record]).iloc[0]
    assert math.isnan(row["production_daily_rank_corr_t"])
    assert math.isnan(row["challenger_daily_rank_corr_t"])
    # 日数の列は記録のまま
    assert row["production_daily_rank_corr_n_days"] == 8
    by_market = build_shadow_rank_corr_by_market([record])
    assert len(by_market) == 4
    assert by_market["daily_rank_corr_t"].isna().all()
    assert list(by_market["daily_rank_corr_n_days"]) == [4, 4, 4, 4]


def test_rank_corr_t_kept_for_week_with_enough_trading_days():
    from src.reporting.shadow_trend import build_shadow_rank_corr_by_market

    def market(t):
        return {"daily_rank_corr_t": t, "daily_rank_corr_n_days": 5}

    # 窓5日の週は t を今の値のまま残す
    wide = _w50_like(
        window_days=5,
        production_daily_rank_corr_by_market={"jp": market(2.6), "us": market(5.0)},
        challenger_daily_rank_corr_by_market={"jp": market(1.1), "us": market(2.2)},
    )
    row = build_shadow_trend([wide]).iloc[0]
    assert row["production_daily_rank_corr_t"] == pytest.approx(3.2)
    assert row["challenger_daily_rank_corr_t"] == pytest.approx(4.1)
    by_market = build_shadow_rank_corr_by_market([wide])
    assert list(by_market["daily_rank_corr_t"]) == pytest.approx([2.6, 5.0, 1.1, 2.2])


def test_rank_corr_t_uses_recorded_trading_days_before_window_days():
    # 記録の取引日の数があれば window_days より先にそれで見る
    record = _w50_like(
        window_days=10,
        production_daily_rank_corr_n_trading_days=3,
        challenger_daily_rank_corr_n_trading_days=6,
    )
    row = build_shadow_trend([record]).iloc[0]
    assert math.isnan(row["production_daily_rank_corr_t"])
    assert row["challenger_daily_rank_corr_t"] == pytest.approx(4.1)
