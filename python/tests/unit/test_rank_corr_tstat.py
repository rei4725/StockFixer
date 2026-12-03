"""日ごとの順位相関の Newey-West の t（src/prediction/rank_corr_tstat.py、#2519）のテスト。

期待値は手で計算した値。
"""

import math
from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

from src.prediction.rank_corr_tstat import daily_rank_corr_tstat, newey_west_t

# 値 [0.1, 0.3, 0.2, 0.4]: 平均 0.25、偏差 [-0.15, 0.05, -0.05, 0.15]
# gamma_0 = (0.0225 + 0.0025 + 0.0025 + 0.0225) / 4 = 0.0125
# gamma_1 = (0.05 * -0.15 + -0.05 * 0.05 + 0.15 * -0.05) / 4 = -0.004375
_VALUES = [0.1, 0.3, 0.2, 0.4]


def test_lag0_is_mean_over_standard_error():
    # 0.25 / sqrt(0.0125 / 4) = sqrt(20)
    assert newey_west_t(_VALUES, 0) == pytest.approx(math.sqrt(20.0))


def test_lag1_adds_autocovariance():
    # 長期の分散 = 0.0125 + 2 * (1 - 1/2) * -0.004375 = 0.008125
    # 0.25 / sqrt(0.008125 / 4) = sqrt(400 / 13)
    assert newey_west_t(_VALUES, 1) == pytest.approx(math.sqrt(400.0 / 13.0))


def test_negative_lag_is_lag0():
    assert newey_west_t(_VALUES, -1) == pytest.approx(math.sqrt(20.0))


@pytest.mark.parametrize("values", [[], [0.3], [0.2, 0.2, 0.2]])
def test_none_when_t_cannot_be_computed(values):
    # 日が2日より少ない・ばらつきが0のときは None（0 にしない）
    assert newey_west_t(values, 0) is None


def _rows(market, day, preds, acts):
    return [
        {"market": market, "date": f"{market}:{day}", "predicted_ratio": p, "actual_ratio": a}
        for p, a in zip(preds, acts)
    ]


def _three_day_rows() -> pd.DataFrame:
    preds = [0.01, 0.02, 0.03]
    rows = (
        _rows("jp", "20261021", preds, [0.01, 0.02, 0.03])  # 順位相関 1
        + _rows("jp", "20261019", preds, [0.03, 0.02, 0.01])  # -1
        + _rows("jp", "20261020", preds, [0.01, 0.03, 0.02])  # 0.5
    )
    return pd.DataFrame(rows)


def test_daily_rank_corr_tstat_lag0():
    # 日ごとの値 [1, -1, 0.5]: 平均 1/6、gamma_0 = 78/36/3 = 13/18
    # t = (1/6) / sqrt(13/18 / 3) = sqrt(54/13) / 6
    result = daily_rank_corr_tstat(_three_day_rows(), horizon=1)
    assert result["daily_rank_corr_n_days"] == 3
    assert result["daily_rank_corr_t"] == pytest.approx(math.sqrt(54.0 / 13.0) / 6.0)


def test_daily_rank_corr_tstat_orders_days_for_lag():
    # 日の順は 19, 20, 21 で値 [-1, 0.5, 1]。偏差 [-7/6, 1/3, 5/6]
    # gamma_1 = (1/3 * -7/6 + 5/6 * 1/3) / 3 = -1/27
    # 長期の分散 = 13/18 - 1/27 = 37/54、t = (1/6) / sqrt(37/54 / 3) = sqrt(162/37) / 6
    result = daily_rank_corr_tstat(_three_day_rows(), horizon=2)
    assert result["daily_rank_corr_t"] == pytest.approx(math.sqrt(162.0 / 37.0) / 6.0)


def test_daily_rank_corr_tstat_none_with_one_day():
    rows = pd.DataFrame(_rows("us", "20261019", [0.01, 0.02], [0.01, 0.02]))
    result = daily_rank_corr_tstat(rows, horizon=1)
    assert result == {"daily_rank_corr_t": None, "daily_rank_corr_n_days": 1}


def test_daily_rank_corr_tstat_empty_rows():
    result = daily_rank_corr_tstat(pd.DataFrame(), horizon=1)
    assert result == {"daily_rank_corr_t": None, "daily_rank_corr_n_days": 0}


def test_mean_matches_baseline_daily_rank_corr():
    from src.prediction.baseline_metrics import baseline_metrics, daily_rank_corr_items

    rows = _three_day_rows()
    corrs = [c for _, c in daily_rank_corr_items(rows)]
    assert sum(corrs) / len(corrs) == pytest.approx(baseline_metrics(rows)["daily_rank_corr"])
    assert baseline_metrics(rows)["daily_rank_corr"] == pytest.approx(1.0 / 6.0)


def _acc_rows() -> pd.DataFrame:
    preds = [0.01, 0.02, 0.03]
    rows = []
    for at, acts in (
        ("20261019_223000", [0.01, 0.02, 0.03]),
        ("20261020_223000", [0.03, 0.02, 0.01]),
        ("20261021_223000", [0.01, 0.03, 0.02]),
    ):
        for sym, p, a in zip(("7203", "6758", "9984"), preds, acts):
            rows.append(
                {
                    "market": "jp",
                    "symbol": sym,
                    "model_name": "production",
                    "predicted_at": at,
                    "horizon": 1,
                    "predicted_ratio": p,
                    "actual_ratio": a,
                    "direction_match": True,
                }
            )
    for sym, p, a in (("AAPL", 0.01, 0.01), ("MSFT", 0.02, 0.02)):
        rows.append(
            {
                "market": "us",
                "symbol": sym,
                "model_name": "production",
                "predicted_at": "20261019_223000",
                "horizon": 1,
                "predicted_ratio": p,
                "actual_ratio": a,
                "direction_match": True,
            }
        )
    return pd.DataFrame(rows)


def test_accuracy_report_four_week_t_and_days():
    from src.prediction.accuracy_report import four_week_rank_corr_tstat

    tstat = four_week_rank_corr_tstat(_acc_rows(), 1)
    assert tstat["window"] == "four_week"
    assert tstat["lag"] == 0
    # 全体は jp の3日と us の1日（順位相関 1）の4日
    assert tstat["daily_rank_corr_n_days"] == 4
    assert tstat["daily_rank_corr_t"] is not None
    jp = tstat["by_market"]["jp"]
    assert jp["daily_rank_corr_n_days"] == 3
    assert jp["daily_rank_corr_t"] == pytest.approx(math.sqrt(54.0 / 13.0) / 6.0)
    assert tstat["by_market"]["us"] == {"daily_rank_corr_t": None, "daily_rank_corr_n_days": 1}


def test_accuracy_report_four_week_t_empty():
    from src.prediction.accuracy_report import four_week_rank_corr_tstat

    tstat = four_week_rank_corr_tstat(pd.DataFrame(), 1)
    assert tstat["daily_rank_corr_t"] is None
    assert tstat["daily_rank_corr_n_days"] == 0
    assert tstat["by_market"] == {}


def test_daily_json_has_t_for_production_and_challenger(tmp_path):
    from src.prediction.accuracy_report import prepare_daily_accuracy_report

    rows = _acc_rows()
    chal = rows.assign(model_name="challenger")
    accuracy = pd.concat([rows, chal], ignore_index=True)
    with (
        patch("src.prediction.db.load_prediction_accuracy", return_value=accuracy),
        patch("src.prediction.db.load_prediction_results", return_value=pd.DataFrame()),
        patch(
            "src.prediction.accuracy_report.challenger_window.current_production_changed_at",
            return_value=None,
        ),
        patch(
            "src.prediction.accuracy_report.filter_current_challenger",
            side_effect=lambda r: (r, _FakeWindow()),
        ),
    ):
        pending = prepare_daily_accuracy_report(
            report_date=date(2026, 10, 22), output_dir=str(tmp_path)
        )
    for model in ("production", "challenger"):
        tstat = pending.sections[model]["1"]["daily_rank_corr_tstat"]
        assert tstat["daily_rank_corr_n_days"] == 4
        assert tstat["by_market"]["jp"]["daily_rank_corr_t"] == pytest.approx(
            math.sqrt(54.0 / 13.0) / 6.0
        )
        # four_week の欄の形は変えない
        assert "daily_rank_corr_t" not in pending.sections[model]["1"]["four_week"]


class _FakeWindow:
    def as_dict(self):
        return {"challenger_trained_at": None}


def test_shadow_fields_overall_and_by_market():
    from src.prediction.shadow_evaluation import _rank_corr_t_fields

    fields = _rank_corr_t_fields("challenger", _acc_rows(), 1)
    assert fields["challenger_daily_rank_corr_n_days"] == 4
    assert fields["challenger_daily_rank_corr_t"] is not None
    jp = fields["challenger_daily_rank_corr_by_market"]["jp"]
    assert jp["daily_rank_corr"] == pytest.approx(1.0 / 6.0)
    assert jp["daily_rank_corr_n_days"] == 3
    assert jp["daily_rank_corr_t"] == pytest.approx(math.sqrt(54.0 / 13.0) / 6.0)
    us = fields["challenger_daily_rank_corr_by_market"]["us"]
    assert us["daily_rank_corr"] == pytest.approx(1.0)
    assert us["daily_rank_corr_t"] is None
    assert us["daily_rank_corr_n_days"] == 1


def test_shadow_fields_empty():
    from src.prediction.shadow_evaluation import _rank_corr_t_fields

    assert _rank_corr_t_fields("production", pd.DataFrame(), 1) == {
        "production_daily_rank_corr_t": None,
        "production_daily_rank_corr_n_days": 0,
        "production_daily_rank_corr_by_market": {},
    }


def test_shadow_record_copies_t_fields():
    from src.prediction.shadow_record import apply_shadow_result, new_weekly_shadow_record

    record = new_weekly_shadow_record(20)
    result = {
        "production_daily_rank_corr": 0.09,
        "production_daily_rank_corr_t": 2.1,
        "production_daily_rank_corr_n_days": 18,
        "production_daily_rank_corr_by_market": {"jp": {"daily_rank_corr_t": 1.5}},
        "challenger_daily_rank_corr_t": None,
        "challenger_daily_rank_corr_n_days": 1,
    }
    apply_shadow_result(record, result)
    assert record["production_daily_rank_corr_t"] == 2.1
    assert record["production_daily_rank_corr_n_days"] == 18
    assert record["production_daily_rank_corr_by_market"] == {"jp": {"daily_rank_corr_t": 1.5}}
    assert record["challenger_daily_rank_corr_t"] is None
    assert record["challenger_daily_rank_corr_n_days"] == 1
    # 結果に無い欄は写さない（前のとおり）
    assert "challenger_daily_rank_corr_by_market" not in record
