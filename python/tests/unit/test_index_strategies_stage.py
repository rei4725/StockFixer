"""指数の流れの戦略の長い期間のバックテストの週の段と結果のファイル（#2227）。取得は差し替える。"""

import json
import math
import os
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date, datetime, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.backtest.index_strategies import simulate_regime_leverage
from src.backtest.index_strategies_code_version import index_strategies_code_version
from src.backtest.index_strategies_report import (
    HISTORY_START,
    LEVERAGE_SWEEP,
    REQUIRED_REPORT_KEYS,
    STRATEGY_KEYS,
    IndexStrategyParams,
    build_index_strategies_report,
    is_report_fresh,
    spliced_bond_returns,
    spliced_leveraged_returns,
)
from src.backtest.index_strategies_stop import simulate_regime_leverage_with_stop, wilder_atr
from src.orchestration.jobs.index_strategies_stage import run_index_strategies_backtest_stage

_STAGE = "src.orchestration.jobs.index_strategies_stage"
_TODAY = date(2026, 12, 5)


def _ohlc(start: str, days: int, seed: int) -> pd.DataFrame:
    index = pd.bdate_range(start, periods=days)
    rng = np.random.default_rng(seed)
    trend = np.linspace(0, 1.0, days) + 0.3 * np.sin(np.linspace(0, 12, days))
    close = 100 * np.exp(trend + rng.normal(0, 0.01, days).cumsum())
    return pd.DataFrame(
        {"Open": close * 0.999, "High": close * 1.01, "Low": close * 0.99, "Close": close},
        index=index,
    )


def _fake_fetch(ticker: str, start: str, end: str) -> pd.DataFrame:
    if ticker == "^IRX":
        frame = _ohlc("2000-01-03", 900, 5)
        frame["Close"] = 4.0
        return frame
    starts = {"QQQ": "2000-01-03", "SPY": "2000-01-03", "TQQQ": "2001-06-01", "SHY": "2001-01-01"}
    return _ohlc(starts[ticker], 900, sum(map(ord, ticker)))


_STAT_KEYS = {"cagr", "max_drawdown", "max_recovery_days", "calmar"}


def test_report_has_all_keys():
    report = build_index_strategies_report(_fake_fetch, "1999-03-10", "2026-12-06")

    assert set(report["strategies"]) == set(STRATEGY_KEYS)
    for stats in report["strategies"].values():
        assert set(stats) == _STAT_KEYS
    assert report["period"]["start"] == "2000-01-03"
    assert report["period"]["trading_days"] == 900
    assert set(report["synthesis"]) == {"leveraged", "bond", "regime", "regime_atr_stop"}
    assert "2001-06-01" in report["synthesis"]["leveraged"]
    assert report["rows"]["QQQ"] == 900
    assert [row["leverage"] for row in report["regime_leverage_sweep"]] == list(LEVERAGE_SWEEP)
    for row in report["regime_leverage_sweep"]:
        assert 0 <= row["max_drawdown"] <= 1
        assert 0 <= row["atr_stop_max_drawdown"] <= 1
        assert set(row["regime"]) == _STAT_KEYS
        assert set(row["regime_atr_stop"]) == _STAT_KEYS


def test_report_raises_without_qqq():
    def fetch(ticker, start, end):
        return pd.DataFrame() if ticker == "QQQ" else _fake_fetch(ticker, start, end)

    with pytest.raises(ValueError, match="QQQ"):
        build_index_strategies_report(fetch, "1999-03-10", "2026-12-06")


def test_stage_writes_file(tmp_path):
    path = run_index_strategies_backtest_stage(_TODAY, _fake_fetch, str(tmp_path))

    assert path == os.path.join(str(tmp_path), "2026-12-05.json")
    with open(path, encoding="utf-8") as f:
        written = json.load(f)
    assert written["as_of"] == "2026-12-05"
    assert set(written["strategies"]) == set(STRATEGY_KEYS)
    assert written["params"]["regime_symbol"] == "SPY"


def test_stage_params_copy_paper_strategy_settings(tmp_path):
    from config import settings

    path = run_index_strategies_backtest_stage(_TODAY, _fake_fetch, str(tmp_path))

    with open(path, encoding="utf-8") as f:
        params = json.load(f)["params"]
    assert params == {
        "lev_ratio": settings.ALLOCATION_STRATEGY_TQQQ_RATIO,
        "rebalance_days": settings.ALLOCATION_STRATEGY_REBALANCE_YEARS * 252,
        "regime_symbol": settings.REGIME_LEVERAGE_SYMBOL,
        "regime_leverage": settings.REGIME_LEVERAGE_RATIO,
        "atr_mult": settings.REGIME_LEVERAGE_INITIAL_STOP_ATR_MULT,
        "annual_interest": settings.REGIME_LEVERAGE_INTEREST_ANNUAL,
        "one_way_cost": settings.REGIME_LEVERAGE_SLIPPAGE_PCT + 0.0033,
    }


def test_stage_fetches_from_history_start_to_day_after_today(tmp_path):
    calls = []

    def fetch(ticker, start, end):
        calls.append((start, end))
        return _fake_fetch(ticker, start, end)

    assert run_index_strategies_backtest_stage(_TODAY, fetch, str(tmp_path)) is not None

    assert calls
    assert set(calls) == {(HISTORY_START, "2026-12-06")}


def test_stage_uses_japan_date_when_today_omitted(tmp_path):
    # UTC では 2026-12-04 15:30 で、日本時間ではもう 12-05 の 00:30
    utc_now = datetime(2026, 12, 4, 15, 30, tzinfo=timezone.utc)
    jst_now = utc_now.astimezone(ZoneInfo("Asia/Tokyo"))
    calls = []

    def fetch(ticker, start, end):
        calls.append(end)
        return _fake_fetch(ticker, start, end)

    with patch("src.utils.japan_time.now_jst", return_value=jst_now):
        path = run_index_strategies_backtest_stage(fetch=fetch, output_dir=str(tmp_path))

    assert path == os.path.join(str(tmp_path), "2026-12-05.json")
    assert set(calls) == {"2026-12-06"}


def test_stage_failure_warns_and_writes_nothing(tmp_path):
    fetch = MagicMock(side_effect=RuntimeError("取得失敗"))
    with patch(f"{_STAGE}.logger") as mock_logger:
        assert run_index_strategies_backtest_stage(_TODAY, fetch, str(tmp_path)) is None

    mock_logger.warning.assert_called_once()
    assert os.listdir(tmp_path) == []


def _read_record(record_dir) -> dict:
    with open(os.path.join(str(record_dir), "2026-12-05.json"), encoding="utf-8") as f:
        return json.load(f)


def test_stage_record_written(tmp_path):
    from src.orchestration.jobs.index_strategies_stage import _default_params

    out, rec = tmp_path / "out", tmp_path / "rec"
    path = run_index_strategies_backtest_stage(_TODAY, _fake_fetch, str(out), record_dir=str(rec))

    record = _read_record(rec)
    assert path == os.path.join(str(out), "2026-12-05.json")
    assert record["outcome"] == "written"
    assert record["path"] == path
    assert record["error"] is None
    assert record["params"] == asdict(_default_params())
    assert os.listdir(out) == ["2026-12-05.json"]


def test_stage_record_fresh(tmp_path):
    from src.orchestration.jobs.index_strategies_stage import _default_params

    out, rec = tmp_path / "out", tmp_path / "rec"
    out.mkdir()
    (out / "2026-11-28.json").write_text(
        _report_text_with(asdict(_default_params())), encoding="utf-8"
    )

    assert run_index_strategies_backtest_stage(_TODAY, MagicMock(), str(out), str(rec)) is None

    record = _read_record(rec)
    assert record["outcome"] == "fresh"
    assert record["path"] is None
    assert record["error"] is None
    assert record["params"] == asdict(_default_params())


def test_stage_record_failed(tmp_path):
    out, rec = tmp_path / "out", tmp_path / "rec"
    fetch = MagicMock(side_effect=RuntimeError("取得失敗"))

    assert run_index_strategies_backtest_stage(_TODAY, fetch, str(out), str(rec)) is None

    record = _read_record(rec)
    assert record["outcome"] == "failed"
    assert record["path"] is None
    assert "取得失敗" in record["error"]
    assert not out.exists() or os.listdir(out) == []


def test_stage_record_write_failure_keeps_return(tmp_path):
    out, rec = tmp_path / "out", tmp_path / "rec"
    with (
        patch(f"{_STAGE}.write_json_atomic", side_effect=OSError("書けない")),
        patch(f"{_STAGE}.logger") as mock_logger,
    ):
        path = run_index_strategies_backtest_stage(_TODAY, _fake_fetch, str(out), str(rec))

    assert path == os.path.join(str(out), "2026-12-05.json")
    mock_logger.warning.assert_called_once()
    assert not rec.exists() or os.listdir(rec) == []


def test_stage_no_record_when_only_output_dir_given(tmp_path):
    results = tmp_path / "results"
    with patch("src.utils.data_path_utils.get_results_dir", return_value=str(results)):
        run_index_strategies_backtest_stage(_TODAY, _fake_fetch, str(tmp_path / "out"))

    assert not results.exists()


def test_stage_record_defaults_under_results_when_no_dirs(tmp_path):
    with patch("src.utils.data_path_utils.get_results_dir", return_value=str(tmp_path)):
        path = run_index_strategies_backtest_stage(_TODAY, _fake_fetch)

    record = _read_record(tmp_path / "index_strategies_stage")
    assert record["outcome"] == "written"
    assert record["path"] == path
    assert path == os.path.join(str(tmp_path), "backtest", "index_strategies", "2026-12-05.json")


def _complete_report_text() -> str:
    """今のコードの書く鍵と今のコードの版がそろった結果のファイルの中身。"""
    content: dict = {key: {} for key in REQUIRED_REPORT_KEYS}
    content["code_version"] = index_strategies_code_version()
    return json.dumps(content)


def test_stage_skips_when_recent_file_exists(tmp_path):
    from src.orchestration.jobs.index_strategies_stage import _default_params

    # 計算の値と期間の頭が今の値と同じ30日以内のファイル（#3164）
    (tmp_path / "2026-11-28.json").write_text(
        _report_text_with(asdict(_default_params())), encoding="utf-8"
    )
    fetch = MagicMock()

    assert run_index_strategies_backtest_stage(_TODAY, fetch, str(tmp_path)) is None
    fetch.assert_not_called()


def test_stage_runs_when_file_is_old(tmp_path):
    (tmp_path / "2026-10-31.json").write_text(_complete_report_text(), encoding="utf-8")

    path = run_index_strategies_backtest_stage(_TODAY, _fake_fetch, str(tmp_path))

    assert path is not None and path.endswith("2026-12-05.json")


def test_freshness_boundary(tmp_path):
    (tmp_path / "2026-11-05.json").write_text(_complete_report_text(), encoding="utf-8")
    (tmp_path / "note.txt").write_text("", encoding="utf-8")
    assert is_report_fresh(str(tmp_path), _TODAY)  # 30日
    assert not is_report_fresh(str(tmp_path), date(2026, 12, 6))  # 31日
    assert not is_report_fresh(str(tmp_path / "none"), _TODAY)


def test_required_keys_are_written_by_build():
    report = build_index_strategies_report(_fake_fetch, "1999-03-10", "2026-12-06")

    assert set(REQUIRED_REPORT_KEYS) <= set(report)
    assert {"regime_variant_sweep", "yearly_returns", "max_drawdown_period"} <= set(
        REQUIRED_REPORT_KEYS
    )


@pytest.mark.parametrize(
    "missing", ["regime_variant_sweep", "yearly_returns", "max_drawdown_period"]
)
def test_fresh_is_false_when_recent_file_lacks_key(tmp_path, missing):
    content = {key: {} for key in REQUIRED_REPORT_KEYS if key != missing}
    (tmp_path / "2026-11-28.json").write_text(json.dumps(content), encoding="utf-8")

    assert not is_report_fresh(str(tmp_path), _TODAY)


def test_fresh_is_true_when_recent_file_has_all_keys(tmp_path):
    (tmp_path / "2026-11-28.json").write_text(_complete_report_text(), encoding="utf-8")

    assert is_report_fresh(str(tmp_path), _TODAY)


@pytest.mark.parametrize("text", ["{not json", "", "[1, 2]"])
def test_fresh_is_false_when_recent_file_is_unreadable(tmp_path, text):
    (tmp_path / "2026-11-28.json").write_text(text, encoding="utf-8")

    assert not is_report_fresh(str(tmp_path), _TODAY)


def test_fresh_looks_only_at_latest_file(tmp_path):
    (tmp_path / "2026-11-21.json").write_text(_complete_report_text(), encoding="utf-8")
    (tmp_path / "2026-11-28.json").write_text("{}", encoding="utf-8")

    assert not is_report_fresh(str(tmp_path), _TODAY)


def _report_text_with(params: dict, requested_start: str = HISTORY_START) -> str:
    """鍵がそろい、計算の値と期間の頭を書いた結果のファイルの中身（#3164）。"""
    content: dict = {key: {} for key in REQUIRED_REPORT_KEYS}
    content["code_version"] = index_strategies_code_version()
    content["params"] = params
    content["period"] = {"requested_start": requested_start}
    return json.dumps(content)


def test_fresh_is_true_when_params_and_start_match(tmp_path):
    params = IndexStrategyParams()
    (tmp_path / "2026-11-28.json").write_text(_report_text_with(asdict(params)), encoding="utf-8")

    assert is_report_fresh(str(tmp_path), _TODAY, params=params, requested_start=HISTORY_START)


@pytest.mark.parametrize(
    "key, value",
    [
        ("lev_ratio", 0.7),
        ("rebalance_days", 252),
        ("regime_symbol", "QQQ"),
        ("regime_leverage", 1.5),
        ("atr_mult", 2.5),
        ("annual_interest", 0.04),
    ],
)
def test_fresh_is_false_when_one_param_differs(tmp_path, key, value):
    params = IndexStrategyParams()
    written = {**asdict(params), key: value}
    (tmp_path / "2026-11-28.json").write_text(_report_text_with(written), encoding="utf-8")

    assert not is_report_fresh(str(tmp_path), _TODAY, params=params, requested_start=HISTORY_START)


def test_fresh_is_false_when_requested_start_differs(tmp_path):
    params = IndexStrategyParams()
    (tmp_path / "2026-11-28.json").write_text(
        _report_text_with(asdict(params), requested_start="2000-01-03"), encoding="utf-8"
    )

    assert not is_report_fresh(str(tmp_path), _TODAY, params=params, requested_start=HISTORY_START)


def test_fresh_is_false_when_old_file_lacks_params(tmp_path):
    (tmp_path / "2026-11-28.json").write_text(_complete_report_text(), encoding="utf-8")

    assert not is_report_fresh(
        str(tmp_path), _TODAY, params=IndexStrategyParams(), requested_start=HISTORY_START
    )


def test_stage_reruns_when_recent_file_has_other_params(tmp_path):
    from src.orchestration.jobs.index_strategies_stage import _default_params

    written = {**asdict(_default_params()), "regime_leverage": 9.0}
    (tmp_path / "2026-11-28.json").write_text(_report_text_with(written), encoding="utf-8")
    fetch = MagicMock(side_effect=_fake_fetch)

    path = run_index_strategies_backtest_stage(_TODAY, fetch, str(tmp_path))

    fetch.assert_called()
    assert path == os.path.join(str(tmp_path), "2026-12-05.json")


def test_stage_rewrites_recent_file_lacking_keys(tmp_path):
    (tmp_path / "2026-11-28.json").write_text(
        json.dumps({"as_of": "2026-11-28", "strategies": {}}), encoding="utf-8"
    )
    fetch = MagicMock(side_effect=_fake_fetch)

    path = run_index_strategies_backtest_stage(_TODAY, fetch, str(tmp_path))

    fetch.assert_called()
    assert path == os.path.join(str(tmp_path), "2026-12-05.json")
    with open(path, encoding="utf-8") as f:
        written = json.load(f)
    assert set(REQUIRED_REPORT_KEYS) <= set(written)
    assert written["code_version"] == index_strategies_code_version()
    assert is_report_fresh(str(tmp_path), _TODAY)


@contextmanager
def _fake_conn():
    con = MagicMock()
    con.execute.return_value.fetchone.return_value = (10 * 1024 * 1024,)
    yield con


@patch("src.orchestration.jobs.weekly.run_symbol_master_refresh")
@patch("src.utils.db.retention.purge_old_training_logs", return_value={})
@patch("src.reporting.discord.discord_utils.send_db_maintenance_completion")
@patch("src.utils.db._db_connection", side_effect=_fake_conn)
def test_weekly_path_continues_when_fetch_fails(_conn, mock_send, _purge, _master, tmp_path):
    from src.orchestration.scheduler import run_weekly_db_maintenance

    with (
        patch(f"{_STAGE}._fetch_daily", side_effect=RuntimeError("取得失敗")) as fetch,
        patch("src.utils.data_path_utils.get_results_dir", return_value=str(tmp_path)),
        patch(f"{_STAGE}.logger") as mock_logger,
    ):
        run_weekly_db_maintenance()  # 例外が外に出ないこと

    fetch.assert_called_once()
    mock_logger.warning.assert_called_once()
    mock_send.assert_called_once()
    assert not (tmp_path / "backtest" / "index_strategies").exists() or not os.listdir(
        tmp_path / "backtest" / "index_strategies"
    )


def test_stop_far_away_matches_plain_regime():
    ohlc = _ohlc("2000-01-03", 600, 1)

    with_stop = simulate_regime_leverage_with_stop(ohlc, 2.0, atr_mult=1e9, annual_interest=0.03)
    plain = simulate_regime_leverage(ohlc["Close"], 2.0, annual_interest=0.03)

    pd.testing.assert_series_equal(with_stop, plain, check_names=False)


def test_stop_exits_at_open_when_gapped_below():
    index = pd.bdate_range("2024-01-01", periods=24)  # 月曜から。index[19] は金曜
    close = np.array([100.0] * 19 + [110, 111, 112, 113, 114])
    ohlc = pd.DataFrame(
        {"Open": close, "High": close + 1, "Low": close - 1, "Close": close}, index=index
    )
    ohlc.loc[index[21], ["Open", "Low"]] = [90.0, 89.0]  # 入った後の火曜に線の下で寄る

    equity = simulate_regime_leverage_with_stop(ohlc, 1.0, atr_mult=1.0, ma_window=2)

    # 金曜（index[19]）の終値110で入る（線は 110−ATR14 の約107.4）。月曜は111、火曜は寄り90で出る
    assert math.isclose(equity.iloc[19], 1.0)
    assert math.isclose(equity.iloc[20], 111 / 110)
    assert math.isclose(equity.iloc[21], 90 / 110)
    assert math.isclose(equity.iloc[23], equity.iloc[21])


def test_wilder_atr_seed_and_smoothing():
    index = pd.bdate_range("2024-01-01", periods=16)
    ohlc = pd.DataFrame({"High": 2.0, "Low": 0.0, "Close": 1.0, "Open": 1.0}, index=index)
    atr = wilder_atr(ohlc)
    assert atr.iloc[:13].isna().all()
    assert atr.iloc[13] == pytest.approx(2.0)
    assert atr.iloc[15] == pytest.approx(2.0)


def test_splices_use_real_series_after_first_day():
    index = pd.bdate_range("2024-01-01", periods=4)
    qqq = pd.Series([100.0, 101.0, 102.0, 103.0], index=index)
    tqqq = pd.Series([10.0, 11.0, 11.0], index=index[1:])
    lev = spliced_leveraged_returns(qqq, tqqq)
    assert lev.iloc[1] == pytest.approx(0.03 - 0.0095 / 252)  # TQQQ の初日は合成
    assert lev.iloc[2] == pytest.approx(0.1)
    assert lev.iloc[3] == pytest.approx(0.0)

    irx = pd.Series(5.04, index=index)
    shy = pd.Series([80.0, 88.0], index=index[2:])
    bond = spliced_bond_returns(pd.DatetimeIndex(index), shy, irx)
    assert bond.iloc[0] == 0.0
    assert bond.iloc[1] == pytest.approx(5.04 / 100 / 252)
    assert bond.iloc[2] == pytest.approx(5.04 / 100 / 252)
    assert bond.iloc[3] == pytest.approx(0.1)
