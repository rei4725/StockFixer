"""採点の JSON の件数が direction_match の NULL の行を数えないことのテスト（#2357）。

記録待ちの分割の段差がある銘柄の行は actual_ratio と direction_match を NULL で
保存し直す（prediction_pipeline）。その行は採点の件数・日数・大きさの分位に入れない。
"""

import pandas as pd

from src.prediction.accuracy_report import build_horizon_report


def _row(i: int, predicted_at: str, scored: bool) -> dict:
    pred = (i + 1) * 0.001 * (1 if i % 2 == 0 else -1)
    act = pred if i % 3 else -pred
    return {
        "market": "us" if i % 2 == 0 else "jp",
        "symbol": f"S{i}",
        "model_name": "production",
        "predicted_at": predicted_at,
        "horizon": 1,
        "predicted_ratio": pred,
        "actual_ratio": act if scored else None,
        "direction_match": ((pred > 0) == (act > 0)) if scored else None,
    }


def _today(n_scored: int, n_null: int) -> pd.DataFrame:
    rows = [_row(i, "20261113_120000", True) for i in range(n_scored)]
    rows += [_row(n_scored + i, "20261113_120000", False) for i in range(n_null)]
    return pd.DataFrame(rows)


def _null_only_day(n: int) -> pd.DataFrame:
    return pd.DataFrame([_row(100 + i, "20261106_120000", False) for i in range(n)])


def test_n_scored_excludes_null_rows():
    today = _today(10, 4)
    window = pd.concat([today, _null_only_day(3)], ignore_index=True)
    report = build_horizon_report(today, window, None)

    assert report["n_scored"] == 10
    assert sum(v["n_scored"] for v in report["by_market"].values()) == 10
    assert sum(v["n_scored"] for v in report["by_magnitude"].values()) == 10
    four_week = report["four_week"]
    assert four_week["n_scored"] == 10
    assert sum(v["n_scored"] for v in four_week["by_market"].values()) == 10


def test_null_only_day_not_counted_in_n_days():
    today = _today(10, 4)
    window = pd.concat([today, _null_only_day(3)], ignore_index=True)
    report = build_horizon_report(today, window, None)
    clean = _today(10, 0)
    report_clean = build_horizon_report(clean, clean, None)

    # 市場ごとに基準の日が分かれるため、NULL の行の無い窓の日数と比べる
    assert report_clean["four_week"]["n_days"] >= 1
    assert report["four_week"]["n_days"] == report_clean["four_week"]["n_days"]


def test_null_rows_do_not_change_other_values():
    clean = _today(10, 0)
    mixed = _today(10, 4)
    report_clean = build_horizon_report(clean, clean, None)
    report_mixed = build_horizon_report(mixed, mixed, None)

    for key in ("n_scored", "direction_accuracy", "mean_abs_error", "n_baseline", "mae"):
        assert report_mixed[key] == report_clean[key]
    assert report_mixed["by_magnitude"] == report_clean["by_magnitude"]
    assert report_mixed["four_week"] == report_clean["four_week"]


def test_all_null_today_counts_zero():
    today = _today(0, 4)
    report = build_horizon_report(today, today, None)

    assert report["n_scored"] == 0
    assert report["four_week"]["n_days"] == 0
    assert report["by_magnitude"] == {}
