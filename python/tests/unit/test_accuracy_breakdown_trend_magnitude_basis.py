"""内訳の流れの表が by_magnitude の切り方の印で日を分けるテスト（#3279）。

印の無い前の JSON（市場を混ぜた五分位）と、印のある JSON（市場ごとの五分位）を
同じ重み付きの平均に入れない。期待値は下の偽の入力から手で計算した値で書く。
"""

import json

import pytest

from src.reporting.accuracy_breakdown_trend import (
    LEGACY_MAGNITUDE_BASIS,
    load_breakdown_trend,
    summarize_breakdown_trend,
)


def _bucket(n, acc):
    return {"n_scored": n, "direction_accuracy": acc, "mean_abs_error": 0.01}


def _write(dir_path, day, section):
    report = {"date": day, "models": {"production": {"1": section}}}
    (dir_path / f"{day}.json").write_text(json.dumps(report), encoding="utf-8")


def _section(acc, n, basis=None):
    section = {"by_sector": {"Tech": _bucket(n, acc)}, "by_magnitude": {"q5": _bucket(n, acc)}}
    if basis is not None:
        section["magnitude_basis"] = basis
    return section


def test_magnitude_summary_splits_by_basis(tmp_path):
    _write(tmp_path, "2026-12-10", _section(0.2, 10))
    _write(tmp_path, "2026-12-11", _section(0.4, 10))
    _write(tmp_path, "2026-12-15", _section(0.8, 10, basis="market"))
    _write(tmp_path, "2026-12-16", _section(0.6, 30, basis="market"))

    df = load_breakdown_trend(str(tmp_path), kind="magnitude")
    assert list(df["magnitude_basis"]) == [LEGACY_MAGNITUDE_BASIS] * 2 + ["market"] * 2

    summary = summarize_breakdown_trend(df, window=5)
    assert len(summary) == 2
    by_basis = {row["magnitude_basis"]: row for _, row in summary.iterrows()}
    # (0.8*10 + 0.6*30) / 40 = 0.65。混ぜて切った日の 0.2・0.4 は入らない
    assert by_basis["market"]["direction_accuracy_wavg"] == pytest.approx(0.65)
    assert by_basis["market"]["n_days"] == 2
    # (0.2*10 + 0.4*10) / 20 = 0.3
    assert by_basis[LEGACY_MAGNITUDE_BASIS]["direction_accuracy_wavg"] == pytest.approx(0.3)


def test_window_counts_days_within_basis(tmp_path):
    _write(tmp_path, "2026-12-10", _section(0.2, 10))
    _write(tmp_path, "2026-12-15", _section(0.8, 10, basis="market"))

    summary = summarize_breakdown_trend(load_breakdown_trend(str(tmp_path), kind="magnitude"), 1)
    by_basis = {row["magnitude_basis"]: row for _, row in summary.iterrows()}
    assert by_basis["market"]["direction_accuracy_wavg"] == pytest.approx(0.8)
    assert by_basis[LEGACY_MAGNITUDE_BASIS]["direction_accuracy_wavg"] == pytest.approx(0.2)


def test_sector_rows_have_empty_basis_and_are_not_split(tmp_path):
    _write(tmp_path, "2026-12-11", _section(0.4, 10))
    _write(tmp_path, "2026-12-15", _section(0.8, 10, basis="market"))

    df = load_breakdown_trend(str(tmp_path), kind="sector")
    assert list(df["magnitude_basis"]) == ["", ""]
    summary = summarize_breakdown_trend(df, window=5)
    assert len(summary) == 1
    # (0.4*10 + 0.8*10) / 20 = 0.6
    assert summary.iloc[0]["direction_accuracy_wavg"] == pytest.approx(0.6)
