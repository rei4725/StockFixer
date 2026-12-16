"""backtest_promotion.old_production（見張りの5日の旧 production の物差し）のテスト。"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.prediction.backtest_promotion import old_production as op

_BACKUPS = [
    "/models/unified/UnifiedStockXGBoost_20261001_223000.joblib",
    "/models/unified/UnifiedStockLightGBM_20261001_223000.joblib",
]
_SYMBOLS = ["0000", "0001", "0002", "0003"]


def _watch_rows(new: list[float], actual: list[float]) -> pd.DataFrame:
    """2026-10-02〜06 の UTC 22:30（JST の翌朝 07:30）に予想した jp の採点済みの行。"""
    rows = []
    for i in range(5):
        day = (pd.Timestamp("2026-10-02") + pd.Timedelta(days=i)).strftime("%Y%m%d")
        for symbol, p, a in zip(_SYMBOLS, new, actual):
            rows.append(
                {
                    "market": "jp",
                    "symbol": symbol,
                    "predicted_at": f"{day}_223000",
                    "predicted_ratio": p,
                    "actual_ratio": a,
                }
            )
    return pd.DataFrame(rows)


def _features(market: str, symbol: str, raise_on_error: bool = False) -> pd.DataFrame:
    days = pd.date_range("2026-09-28", "2026-10-08")
    return pd.DataFrame({"date": days, "f": [d.day for d in days], "y": 0.0, "market_encoded": 1})


def _ohlcv(market: str, symbol: str, start_date=None, raise_on_error=False) -> pd.DataFrame:
    days = pd.date_range("2026-09-28", "2026-10-08")
    return pd.DataFrame({"Close": 100.0}, index=days)


@pytest.fixture
def env(monkeypatch):
    load = MagicMock(side_effect=lambda name, model_dir=None: f"model:{name}")
    monkeypatch.setattr(op, "load_unified_model", load)
    monkeypatch.setattr(op, "load_stock_features", MagicMock(side_effect=_features))
    monkeypatch.setattr(op, "load_raw_ohlcv", MagicMock(side_effect=_ohlcv))
    return {"load": load}


def _predict_with(old_by_symbol: dict, calls: list):
    def fake(latest_X, price, market, symbol, horizon, models, weights_fn=None):
        calls.append((int(latest_X["f"].iloc[0]), price, [name for name, _ in models]))
        value = old_by_symbol[symbol]
        if isinstance(value, Exception):
            raise value
        return None if value is None else SimpleNamespace(diff_ratio=value, model_count=2)

    return fake


def test_measures_old_production_on_the_same_rows(env, monkeypatch):
    calls: list = []
    old = {"0000": 0.03, "0001": 0.01, "0002": -0.01, "0003": -0.03}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, calls))
    # 新しいモデルは全部上がると言い順位も逆。旧 production は順位も向きも当たる
    rows = _watch_rows([0.01, 0.02, 0.03, 0.04], [0.02, 0.01, -0.01, -0.02])

    result = op.measure_old_production(_BACKUPS, rows)

    assert result["reason"] is None
    assert result["n_watch_rows"] == 20
    assert result["n_compared"] == 20
    assert result["old"]["n_baseline"] == 20
    assert result["new"]["n_baseline"] == 20
    assert result["old"]["rank_corr"] > 0 > result["new"]["rank_corr"]
    assert result["old"]["hit_rate_minus_majority"] > result["new"]["hit_rate_minus_majority"]
    # 写しは本番の名前で重みを引き、写しの置き場から読む
    assert {c[2][0] for c in calls} == {"UnifiedStockXGBoost"}
    assert all(c[2] == ["UnifiedStockXGBoost", "UnifiedStockLightGBM"] for c in calls)
    env["load"].assert_any_call("UnifiedStockXGBoost_20261001_223000", model_dir="/models/unified")
    # UTC 10-02 22:30 は JST 10-03 07:30。基準の日は引けていた 10-02 の行と終値
    assert sorted({c[0] for c in calls}) == [2, 3, 4, 5, 6]
    assert {c[1] for c in calls} == {100.0}


def test_unreadable_backup_is_not_measured(env):
    env["load"].side_effect = FileNotFoundError("写しが無い")

    result = op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))

    assert result["old"] is None and result["new"] is None
    assert result["n_compared"] == 0
    assert result["reason"].startswith(op.UNREADABLE_BACKUPS)
    assert "写しが無い" in result["reason"]


def test_real_loader_on_a_missing_file_is_not_measured(tmp_path, monkeypatch):
    from src.prediction.unified_model_pipeline import load_unified_model

    monkeypatch.setattr(op, "load_unified_model", load_unified_model)
    backups = [str(tmp_path / "UnifiedStockXGBoost_20261001_223000.joblib")]

    result = op.measure_old_production(backups, _watch_rows([0.01] * 4, [0.01] * 4))

    assert result["reason"].startswith(op.UNREADABLE_BACKUPS)


def test_no_backups_or_a_missing_model_is_not_measured(env):
    rows = _watch_rows([0.01] * 4, [0.01] * 4)
    assert op.measure_old_production([], rows)["reason"] == op.NO_BACKUPS
    result = op.measure_old_production(_BACKUPS[:1], rows)
    assert result["reason"].startswith(op.MISSING_BACKUPS)
    assert "UnifiedStockLightGBM" in result["reason"]


def test_no_prediction_on_the_same_rows_is_not_measured(env, monkeypatch):
    failed = {s: RuntimeError("全モデルが失敗") for s in _SYMBOLS}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(failed, []))

    result = op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))

    assert result["reason"] == op.NO_PREDICTIONS
    assert result["n_compared"] == 0
    assert result["skipped"]["no_prediction"] == 20
    assert result["old"] is None


def test_too_few_predictions_on_the_same_rows_is_not_measured(env, monkeypatch):
    # 4 銘柄のうち 1 銘柄しか予想が出ない（5 行 < 20 行の 8 割）
    old = {"0000": 0.01, "0001": None, "0002": None, "0003": None}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, []))

    result = op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))

    assert result["reason"].startswith(op.SHORT_PREDICTIONS)
    assert result["n_compared"] == 5
    assert result["need_rows"] == pytest.approx(16.0)
    assert result["old"] is None


def test_rows_without_features_or_price_are_skipped(env, monkeypatch):
    old = {s: 0.01 for s in _SYMBOLS}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, []))
    monkeypatch.setattr(op, "load_stock_features", MagicMock(return_value=pd.DataFrame()))

    result = op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))

    assert result["skipped"]["no_features"] == 20
    assert result["reason"] == op.NO_PREDICTIONS

    monkeypatch.setattr(op, "load_stock_features", MagicMock(side_effect=_features))
    monkeypatch.setattr(op, "load_raw_ohlcv", MagicMock(return_value=pd.DataFrame()))
    result = op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))
    assert result["skipped"]["no_price"] == 20


def test_price_read_failure_raises_instead_of_no_price(env, monkeypatch):
    # 値段を DB から読めない銘柄は no_price に数えて続けず、例外にする（#2411）
    old = {s: 0.01 for s in _SYMBOLS}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, []))

    def _load(market, symbol, start_date=None, raise_on_error=False):
        if symbol != "0001":
            return _ohlcv(market, symbol)
        if raise_on_error:
            raise RuntimeError("DB が一時に落ちた")
        return None

    monkeypatch.setattr(op, "load_raw_ohlcv", MagicMock(side_effect=_load))

    with pytest.raises(RuntimeError, match="DB が一時に落ちた"):
        op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))


def test_symbol_without_bars_is_still_counted_as_no_price(env, monkeypatch):
    # 足が本当に無い銘柄（None）は今までどおり no_price に数え、残りの行で比べる
    old = {s: 0.01 for s in _SYMBOLS}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, []))
    monkeypatch.setattr(
        op,
        "load_raw_ohlcv",
        MagicMock(side_effect=lambda m, s, **kw: None if s == "0001" else _ohlcv(m, s)),
    )

    result = op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))

    assert result["skipped"]["no_price"] == 5
    assert result["n_compared"] == 15


# 2026-11-23（月）は勤労感謝の日。足は平日だけで、その日は無い（#3427）
_HOLIDAY = pd.Timestamp("2026-11-23")


def _bdays() -> pd.DatetimeIndex:
    days = pd.bdate_range("2026-11-16", "2026-12-04")
    return days[days != _HOLIDAY]


def _bday_features(market: str, symbol: str, raise_on_error: bool = False) -> pd.DataFrame:
    days = _bdays()
    return pd.DataFrame({"date": days, "f": [d.day for d in days], "y": 0.0, "market_encoded": 1})


def _bday_ohlcv(market: str, symbol: str, start_date=None, raise_on_error=False) -> pd.DataFrame:
    # 本物の load_raw_ohlcv と同じく、start_date より前の足は返さない
    days = _bdays()
    if start_date is not None:
        days = days[days >= pd.Timestamp(start_date)]
    return pd.DataFrame({"Close": [float(d.day) for d in days]}, index=days)


def _rows_at(predicted_ats: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "market": "jp",
                "symbol": s,
                "predicted_at": p,
                "predicted_ratio": 0.01,
                "actual_ratio": 0.01,
            }
            for p in predicted_ats
            for s in _SYMBOLS
        ]
    )


@pytest.mark.parametrize(
    "predicted_at",
    [
        "20261123_223000",  # JST 11-24 07:30。基準の日 11-23 は休場日
        "20261129_223000",  # JST 11-30（月）07:30。基準の日 11-29 は日曜
    ],
)
def test_holiday_or_weekend_base_uses_the_last_bar_close(env, monkeypatch, predicted_at):
    calls: list = []
    old = {s: 0.01 for s in _SYMBOLS}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, calls))
    monkeypatch.setattr(op, "load_stock_features", MagicMock(side_effect=_bday_features))
    monkeypatch.setattr(op, "load_raw_ohlcv", MagicMock(side_effect=_bday_ohlcv))

    result = op.measure_old_production(_BACKUPS, _rows_at([predicted_at]))

    assert result["skipped"]["no_price"] == 0
    assert result["n_compared"] == 4
    # 使う行は基準の日の前の最後の足（11-20 金 か 11-27 金）で、その日の終値を引く
    last = 20 if predicted_at.startswith("20261123") else 27
    assert {(c[0], c[1]) for c in calls} == {(last, float(last))}


def test_first_day_of_a_holiday_swap_is_compared(env, monkeypatch):
    # 11-23（休場日）の夜に入れ替え、見張りは JST 11-24〜11-28 の朝の行
    calls: list = []
    old = {s: 0.01 for s in _SYMBOLS}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, calls))
    monkeypatch.setattr(op, "load_stock_features", MagicMock(side_effect=_bday_features))
    monkeypatch.setattr(op, "load_raw_ohlcv", MagicMock(side_effect=_bday_ohlcv))
    ats = [f"202611{d}_223000" for d in (23, 24, 25, 26, 27)]

    result = op.measure_old_production(_BACKUPS, _rows_at(ats))

    assert result["n_compared"] == 20
    assert result["skipped"]["no_price"] == 0
    assert sorted({c[0] for c in calls}) == [20, 24, 25, 26, 27]
    assert result["skipped_by_day"] == {}


def test_skipped_rows_are_counted_by_day(env, monkeypatch):
    old = {s: 0.01 for s in _SYMBOLS}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, []))
    monkeypatch.setattr(
        op,
        "load_raw_ohlcv",
        MagicMock(side_effect=lambda m, s, **kw: None if s == "0001" else _ohlcv(m, s)),
    )

    result = op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))

    assert result["skipped_by_day"] == {
        f"jp:2026-10-0{d}": {"no_features": 0, "no_price": 1, "no_prediction": 0}
        for d in range(2, 7)
    }


# --- _last_row_pos と、特徴量の欠けた銘柄の枝（#3450） ---


def test_last_row_pos_skips_unreadable_days_and_includes_the_base_day():
    row_days = pd.Series(pd.to_datetime(["2026-10-01", None, "2026-10-03", None, "2026-10-06"]))

    # 基準の日と同じ日の行を使う（d <= base の境）
    assert op._last_row_pos(row_days, pd.Timestamp("2026-10-03")) == 2
    # 読めない日（NaT）は飛ばし、その前の読める行を使う
    assert op._last_row_pos(row_days, pd.Timestamp("2026-10-05")) == 2
    assert op._last_row_pos(row_days, pd.Timestamp("2026-10-02")) == 0
    assert op._last_row_pos(row_days, pd.Timestamp("2026-10-06")) == 4


def test_last_row_pos_is_none_when_every_row_is_after_the_base_or_unreadable():
    later = pd.Series(pd.to_datetime(["2026-10-04", "2026-10-05"]))
    assert op._last_row_pos(later, pd.Timestamp("2026-10-03")) is None
    unreadable = pd.Series(pd.to_datetime([None, None]))
    assert op._last_row_pos(unreadable, pd.Timestamp("2026-10-03")) is None


def test_unreadable_feature_date_uses_the_previous_row(env, monkeypatch):
    # 10-03 の日付が読めない（errors="coerce" で NaT）。基準の日 10-03 の行は 10-02 の行を使う
    calls: list = []
    old = {s: 0.01 for s in _SYMBOLS}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, calls))

    def _features_with_bad_date(market, symbol, raise_on_error=False):
        df = _features(market, symbol)
        dates = df["date"].dt.strftime("%Y-%m-%d").tolist()
        dates[dates.index("2026-10-03")] = "not-a-date"
        return df.assign(date=dates)

    monkeypatch.setattr(op, "load_stock_features", MagicMock(side_effect=_features_with_bad_date))

    result = op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))

    assert result["n_compared"] == 20
    assert result["skipped_by_day"] == {}
    # 基準の日 10-02 と 10-03 はどちらも 10-02 の行（f=2）、残りはその日の行
    assert sorted(c[0] for c in calls) == sorted([2, 2, 4, 5, 6] * 4)


def _features_between(start: str, end: str):
    def load(market, symbol, raise_on_error=False):
        days = pd.date_range(start, end)
        return pd.DataFrame(
            {"date": days, "f": [d.day for d in days], "y": 0.0, "market_encoded": 1}
        )

    return load


def test_features_starting_after_some_base_days_count_those_days_as_no_features(env, monkeypatch):
    old = {s: 0.01 for s in _SYMBOLS}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, []))
    monkeypatch.setattr(
        op,
        "load_stock_features",
        MagicMock(side_effect=_features_between("2026-10-04", "2026-10-08")),
    )
    ohlcv = MagicMock(side_effect=_ohlcv)
    monkeypatch.setattr(op, "load_raw_ohlcv", ohlcv)

    result = op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))

    assert result["skipped"] == {"no_features": 8, "no_price": 0, "no_prediction": 0}
    assert result["n_compared"] == 12
    assert result["skipped_by_day"] == {
        f"jp:2026-10-0{d}": {"no_features": 4, "no_price": 0, "no_prediction": 0} for d in (2, 3)
    }
    # 値段は使う行の最も古い日（10-04）から読む
    assert {c.kwargs["start_date"] for c in ohlcv.call_args_list} == {pd.Timestamp("2026-10-04")}


def test_features_only_after_every_base_day_do_not_read_prices(env, monkeypatch):
    old = {s: 0.01 for s in _SYMBOLS}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, []))
    monkeypatch.setattr(
        op,
        "load_stock_features",
        MagicMock(side_effect=_features_between("2026-10-07", "2026-10-08")),
    )
    ohlcv = MagicMock(side_effect=_ohlcv)
    monkeypatch.setattr(op, "load_raw_ohlcv", ohlcv)

    result = op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))

    ohlcv.assert_not_called()
    assert result["skipped"]["no_features"] == 20
    assert result["reason"] == op.NO_PREDICTIONS
    assert result["skipped_by_day"] == {
        f"jp:2026-10-0{d}": {"no_features": 4, "no_price": 0, "no_prediction": 0}
        for d in range(2, 7)
    }


def test_features_without_a_date_column_count_every_row_as_no_features(env, monkeypatch):
    old = {s: 0.01 for s in _SYMBOLS}
    monkeypatch.setattr(op, "ensemble_diff_ratio", _predict_with(old, []))
    monkeypatch.setattr(
        op,
        "load_stock_features",
        MagicMock(side_effect=lambda m, s, **kw: _features(m, s).drop(columns=["date"])),
    )
    ohlcv = MagicMock(side_effect=_ohlcv)
    monkeypatch.setattr(op, "load_raw_ohlcv", ohlcv)

    result = op.measure_old_production(_BACKUPS, _watch_rows([0.01] * 4, [0.01] * 4))

    ohlcv.assert_not_called()
    assert result["skipped"] == {"no_features": 20, "no_price": 0, "no_prediction": 0}
    assert result["reason"] == op.NO_PREDICTIONS
