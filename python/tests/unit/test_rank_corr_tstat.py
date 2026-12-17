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


def _five_day_rows() -> pd.DataFrame:
    preds = [0.01, 0.02, 0.03]
    rows = (
        _rows("jp", "20261021", preds, [0.01, 0.02, 0.03])  # 順位相関 1
        + _rows("jp", "20261019", preds, [0.03, 0.02, 0.01])  # -1
        + _rows("jp", "20261020", preds, [0.01, 0.03, 0.02])  # 0.5
        + _rows("jp", "20261023", preds, [0.01, 0.02, 0.03])  # 1
        + _rows("jp", "20261022", preds, [0.01, 0.03, 0.02])  # 0.5
    )
    return pd.DataFrame(rows)


# 日の順 19..23 の値 [-1, 0.5, 1, 0.5, 1]: 平均 0.4、偏差 [-1.4, 0.1, 0.6, 0.1, 0.6]
# gamma_0 = (1.96 + 0.01 + 0.36 + 0.01 + 0.36) / 5 = 0.54
# 手で計算した t（ラグ0）= 0.4 / sqrt(0.54 / 5) = 0.4 * sqrt(250/27)
_FIVE_DAY_T_LAG0 = 0.4 * math.sqrt(250.0 / 27.0)


def test_daily_rank_corr_tstat_lag0():
    result = daily_rank_corr_tstat(_five_day_rows(), horizon=1)
    assert result["daily_rank_corr_n_days"] == 5
    assert result["daily_rank_corr_t"] == pytest.approx(_FIVE_DAY_T_LAG0)


def test_daily_rank_corr_tstat_orders_days_for_lag():
    # 手で計算: 日の順の偏差 [-1.4, 0.1, 0.6, 0.1, 0.6] で
    # gamma_1 = (0.1 * -1.4 + 0.6 * 0.1 + 0.1 * 0.6 + 0.6 * 0.1) / 5 = 0.008、
    # 長期の分散 = 0.54 + 2 * (1 - 1/2) * 0.008 = 0.548、t = 0.4 * sqrt(5 / 0.548)
    result = daily_rank_corr_tstat(_five_day_rows(), horizon=2)
    assert result["daily_rank_corr_t"] == pytest.approx(0.4 * math.sqrt(1250.0 / 137.0))


def test_daily_rank_corr_tstat_none_with_one_day():
    rows = pd.DataFrame(_rows("us", "20261019", [0.01, 0.02], [0.01, 0.02]))
    result = daily_rank_corr_tstat(rows, horizon=1)
    assert result == {
        "daily_rank_corr_t": None,
        "daily_rank_corr_n_days": 1,
        "daily_rank_corr_n_trading_days": 1,
    }


def test_daily_rank_corr_tstat_empty_rows():
    result = daily_rank_corr_tstat(pd.DataFrame(), horizon=1)
    assert result == {
        "daily_rank_corr_t": None,
        "daily_rank_corr_n_days": 0,
        "daily_rank_corr_n_trading_days": 0,
    }


def test_mean_matches_baseline_daily_rank_corr():
    from src.prediction.baseline_metrics import baseline_metrics, daily_rank_corr_items

    rows = _five_day_rows()
    corrs = [c for _, c in daily_rank_corr_items(rows)]
    assert sum(corrs) / len(corrs) == pytest.approx(baseline_metrics(rows)["daily_rank_corr"])
    assert baseline_metrics(rows)["daily_rank_corr"] == pytest.approx(0.4)


def _acc_rows() -> pd.DataFrame:
    preds = [0.01, 0.02, 0.03]
    rows = []
    for at, acts in (
        ("20261019_223000", [0.01, 0.02, 0.03]),
        ("20261020_223000", [0.03, 0.02, 0.01]),
        ("20261021_223000", [0.01, 0.03, 0.02]),
        ("20261022_223000", [0.01, 0.03, 0.02]),
        ("20261023_223000", [0.01, 0.02, 0.03]),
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
    # 全体は jp の5日と us の1日（順位相関 1）の6つ。取引日は5日
    assert tstat["daily_rank_corr_n_days"] == 6
    assert tstat["daily_rank_corr_n_trading_days"] == 5
    assert tstat["daily_rank_corr_t"] is not None
    jp = tstat["by_market"]["jp"]
    assert jp["daily_rank_corr_n_days"] == 5
    assert jp["daily_rank_corr_t"] == pytest.approx(_FIVE_DAY_T_LAG0)
    assert tstat["by_market"]["us"] == {
        "daily_rank_corr_t": None,
        "daily_rank_corr_n_days": 1,
        "daily_rank_corr_n_trading_days": 1,
    }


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
        assert tstat["daily_rank_corr_n_days"] == 6
        assert tstat["by_market"]["jp"]["daily_rank_corr_t"] == pytest.approx(_FIVE_DAY_T_LAG0)
        # four_week の欄の形は変えない
        assert "daily_rank_corr_t" not in pending.sections[model]["1"]["four_week"]


class _FakeWindow:
    def as_dict(self):
        return {"challenger_trained_at": None}


def test_shadow_fields_overall_and_by_market():
    from src.prediction.shadow_evaluation import _rank_corr_t_fields

    fields = _rank_corr_t_fields("challenger", _acc_rows(), 1)
    assert fields["challenger_daily_rank_corr_n_days"] == 6
    assert fields["challenger_daily_rank_corr_t"] is not None
    jp = fields["challenger_daily_rank_corr_by_market"]["jp"]
    assert jp["daily_rank_corr"] == pytest.approx(0.4)
    assert jp["daily_rank_corr_n_days"] == 5
    assert jp["daily_rank_corr_t"] == pytest.approx(_FIVE_DAY_T_LAG0)
    us = fields["challenger_daily_rank_corr_by_market"]["us"]
    assert us["daily_rank_corr"] == pytest.approx(1.0)
    assert us["daily_rank_corr_t"] is None
    assert us["daily_rank_corr_n_days"] == 1


def test_shadow_fields_empty():
    from src.prediction.shadow_evaluation import _rank_corr_t_fields

    assert _rank_corr_t_fields("production", pd.DataFrame(), 1) == {
        "production_daily_rank_corr_t": None,
        "production_daily_rank_corr_n_days": 0,
        "production_daily_rank_corr_n_trading_days": 0,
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


def _one_trading_day_two_markets() -> pd.DataFrame:
    # 12-09 の採点（results/accuracy/2026-12-09.json:514-528）の形: 取引日1日に jp と us の値
    preds = [0.01, 0.02, 0.03]
    rows = _rows("jp", "20261208", preds, [0.01, 0.02, 0.03]) + _rows(  # 順位相関 1
        "us", "20261208", preds, [0.01, 0.03, 0.02]
    )  # 0.5
    return pd.DataFrame(rows)


def test_t_none_with_one_trading_day_two_markets():
    # 市場と取引日の組は2つでも、別々の取引日は1日なので t は出さない（#2941）
    result = daily_rank_corr_tstat(_one_trading_day_two_markets(), horizon=1)
    assert result["daily_rank_corr_t"] is None
    assert result["daily_rank_corr_n_days"] == 2
    assert result["daily_rank_corr_n_trading_days"] == 1


def test_n_trading_days_counts_distinct_days():
    result = daily_rank_corr_tstat(_five_day_rows(), horizon=1)
    assert result["daily_rank_corr_n_trading_days"] == 5
    assert result["daily_rank_corr_t"] == pytest.approx(_FIVE_DAY_T_LAG0)


def test_n_trading_days_without_market_prefix():
    preds = [0.01, 0.02, 0.03]
    days = (
        ("20261019", [0.01, 0.02, 0.03]),
        ("20261020", [0.01, 0.03, 0.02]),
        ("20261021", [0.01, 0.02, 0.03]),
        ("20261022", [0.01, 0.03, 0.02]),
        ("20261023", [0.01, 0.02, 0.03]),
    )
    rows = [
        {"date": day, "predicted_ratio": p, "actual_ratio": a}
        for day, acts in days
        for p, a in zip(preds, acts)
    ]
    result = daily_rank_corr_tstat(pd.DataFrame(rows), horizon=1)
    assert result["daily_rank_corr_n_trading_days"] == 5
    assert result["daily_rank_corr_t"] is not None


def _acc_market_days(markets, stamps) -> pd.DataFrame:
    # 市場ごと・predicted_at ごとに3銘柄。日ごとの順位相関は 1 と 0.5 を交互に置く
    preds = [0.01, 0.02, 0.03]
    acts_cycle = ([0.01, 0.02, 0.03], [0.01, 0.03, 0.02])
    rows = []
    for market in markets:
        for i, at in enumerate(stamps):
            for j, (p, a) in enumerate(zip(preds, acts_cycle[i % 2])):
                rows.append(
                    {
                        "market": market,
                        "symbol": f"{market}{j}",
                        "model_name": "production",
                        "predicted_at": at,
                        "horizon": 1,
                        "predicted_ratio": p,
                        "actual_ratio": a,
                        "direction_match": True,
                    }
                )
    return pd.DataFrame(rows)


def test_two_trading_days_two_markets_t_none():
    # 12-17 の採点（results/accuracy/2026-12-17.json:1561-1579）の形: jp・us に取引日2日。
    # 値が4つあっても取引日が5日に届かないので、全体も市場ごとも t は出さない（#3510）
    from src.prediction.accuracy_report import four_week_rank_corr_tstat

    rows = _acc_market_days(("jp", "us"), ("20261208_223000", "20261209_223000"))
    tstat = four_week_rank_corr_tstat(rows, 1)
    assert tstat["daily_rank_corr_n_days"] == 4
    assert tstat["daily_rank_corr_n_trading_days"] == 2
    assert tstat["daily_rank_corr_t"] is None
    for market in ("jp", "us"):
        assert tstat["by_market"][market]["daily_rank_corr_n_trading_days"] == 2
        assert tstat["by_market"][market]["daily_rank_corr_t"] is None


def test_four_trading_days_t_none():
    from src.prediction.accuracy_report import four_week_rank_corr_tstat

    stamps = ("20261019_223000", "20261020_223000", "20261021_223000", "20261022_223000")
    tstat = four_week_rank_corr_tstat(_acc_market_days(("jp",), stamps), 1)
    assert tstat["daily_rank_corr_n_trading_days"] == 4
    assert tstat["daily_rank_corr_t"] is None
    assert tstat["by_market"]["jp"]["daily_rank_corr_n_trading_days"] == 4
    assert tstat["by_market"]["jp"]["daily_rank_corr_t"] is None


def test_shadow_fields_t_none_with_four_trading_day_window():
    # 影の比べの窓が4取引日（results/accuracy/shadow/2026-W50.json の形）なら t は出さない
    from src.prediction.shadow_evaluation import _rank_corr_t_fields

    rows = _acc_rows()
    rows = rows[rows["predicted_at"] != "20261023_223000"]
    fields = _rank_corr_t_fields("challenger", rows, 1)
    assert fields["challenger_daily_rank_corr_n_trading_days"] == 4
    assert fields["challenger_daily_rank_corr_t"] is None
    jp = fields["challenger_daily_rank_corr_by_market"]["jp"]
    assert jp["daily_rank_corr_n_trading_days"] == 4
    assert jp["daily_rank_corr_t"] is None


def _acc_one_trading_day() -> pd.DataFrame:
    # jp・us とも 10-19 の取引日だけ（22:30 UTC は jp の引けの前・us の引けの後で、どちらも 10-19）
    rows = _acc_rows()
    rows = rows[rows["predicted_at"] == "20261019_223000"].copy()
    rows["actual_ratio"] = [0.01, 0.03, 0.02, 0.01, 0.02]  # jp 0.5、us 1
    return rows


def test_accuracy_report_t_none_with_one_trading_day():
    from src.prediction.accuracy_report import four_week_rank_corr_tstat

    tstat = four_week_rank_corr_tstat(_acc_one_trading_day(), 1)
    assert tstat["daily_rank_corr_n_days"] == 2
    assert tstat["daily_rank_corr_n_trading_days"] == 1
    assert tstat["daily_rank_corr_t"] is None
    assert tstat["by_market"]["jp"]["daily_rank_corr_n_trading_days"] == 1
    assert tstat["by_market"]["us"]["daily_rank_corr_n_trading_days"] == 1


def test_shadow_fields_t_none_with_one_trading_day():
    from src.prediction.shadow_evaluation import _rank_corr_t_fields

    fields = _rank_corr_t_fields("challenger", _acc_one_trading_day(), 1)
    assert fields["challenger_daily_rank_corr_n_days"] == 2
    assert fields["challenger_daily_rank_corr_n_trading_days"] == 1
    assert fields["challenger_daily_rank_corr_t"] is None
    jp = fields["challenger_daily_rank_corr_by_market"]["jp"]
    assert jp["daily_rank_corr_n_trading_days"] == 1


def test_shadow_record_copies_n_trading_days():
    from src.prediction.shadow_record import apply_shadow_result, new_weekly_shadow_record

    record = new_weekly_shadow_record(20)
    result = {
        "production_daily_rank_corr_n_trading_days": 9,
        "challenger_daily_rank_corr_n_trading_days": 1,
    }
    apply_shadow_result(record, result)
    assert record["production_daily_rank_corr_n_trading_days"] == 9
    assert record["challenger_daily_rank_corr_n_trading_days"] == 1


def test_accuracy_trend_reads_json_with_n_trading_days():
    from src.reporting.accuracy_trend import build_rank_corr_t_trend

    tstat = {
        "window": "four_week",
        "lag": 0,
        "daily_rank_corr_t": None,
        "daily_rank_corr_n_days": 2,
        "daily_rank_corr_n_trading_days": 1,
        "by_market": {
            "jp": {
                "daily_rank_corr_t": None,
                "daily_rank_corr_n_days": 1,
                "daily_rank_corr_n_trading_days": 1,
            }
        },
    }
    report = {
        "date": "2026-12-09",
        "models": {"production": {"1": {"daily_rank_corr_tstat": tstat}}},
    }
    df = build_rank_corr_t_trend([report])
    assert list(df["market"]) == ["ALL", "jp"]
    assert list(df["daily_rank_corr_n_days"]) == [2.0, 1.0]
    assert df["daily_rank_corr_t"].isna().all()


def test_shadow_trend_reads_record_with_n_trading_days():
    from src.prediction.shadow_record import new_weekly_shadow_record
    from src.reporting.shadow_trend import build_shadow_trend

    record = new_weekly_shadow_record(20)
    record["week"] = "2026-W50"
    record["production_daily_rank_corr_n_days"] = 2
    record["production_daily_rank_corr_n_trading_days"] = 1
    record["challenger_daily_rank_corr_n_trading_days"] = 1
    df = build_shadow_trend([record])
    assert len(df) == 1
    assert df["production_daily_rank_corr_n_days"].iloc[0] == 2.0
