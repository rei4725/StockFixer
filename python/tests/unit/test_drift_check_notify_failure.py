"""日次ドリフトチェックの2つの知らせが例外を投げても、再学習と日次の記録が止まらないことのテスト（#2995）。

差し替えの形は test_drift_check_record_detail.py の job の fixture に倣う。
知らせが成功する回（"none"）と例外を投げる回を同じ期待値で比べる。
"""

import json
import os
from unittest.mock import patch

import pandas as pd
import pytest

from src.domain.types import SymbolTask
from src.orchestration.jobs.drift_check import run_daily_drift_check
from src.orchestration.jobs.drift_record import get_drift_record_dir

_JOB = "src.orchestration.jobs.drift_check"


def _row(market: str, symbol: str, mae: float, hit_rate: float = 0.55) -> dict:
    return {
        "market": market,
        "symbol": symbol,
        "mean_abs_error": mae,
        "direction_accuracy": hit_rate,
        "n_samples": 20,
    }


# 中央値は MAE 0.02・Hit Rate 0.55 のまま。線は MAE 0.03、Hit Rate 0.35
_HEALTHY = [_row("jp", f"S{i}", 0.02) for i in range(20)]
_BAD = [
    _row("us", "HITONLY", 0.021, 0.30),
    _row("jp", "OK", 0.19),
    _row("jp", "FRESH", 0.20),
    _row("us", "SKIPPED", 0.18),
    _row("us", "RAISED", 0.17),
    _row("us", "NOTASK", 0.16),
    _row("us", "BOTH", 0.15, 0.20),
]

# 知らせが成功する回の値。再学習は MAE の悪い順に、FRESH を外し、上限5件の中の NOTASK を飛ばす
_TRAINED = ["OK", "SKIPPED", "RAISED", "BOTH"]
_RETRAINED = [("jp", "OK"), ("us", "BOTH")]
_COUNTS = {"n_triggered": 7, "fresh_skipped": 1, "retrain_targets": 5, "retrain_success": 2}


def _read_record() -> dict:
    record_dir = get_drift_record_dir()
    names = os.listdir(record_dir)
    assert len(names) == 1
    with open(os.path.join(record_dir, names[0]), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def job(monkeypatch):
    """外の世界を差し替えたジョブ。fail に例外を投げさせる口の名を渡して流す。"""
    monkeypatch.setenv("DRIFT_MAX_RETRAIN_PER_RUN", "5")

    def _train(task):
        if task.symbol == "RAISED":
            raise RuntimeError("train failed")
        return {"status": "skipped" if task.symbol == "SKIPPED" else "success"}

    with (
        patch(f"{_JOB}.record_drift_warn_streak"),
        patch(f"{_JOB}._is_recently_retrained", side_effect=lambda m, s: s == "FRESH"),
        patch("src.prediction.training_pipeline.train_models_for_symbol_task") as train,
        patch("src.watchlist.batch_runner.load_target_symbols") as load_symbols,
        patch("src.reporting.discord.discord_utils.send_drift_retrain_notification") as notify,
        patch(
            "src.reporting.discord.discord_utils.send_feature_suggestion_notification"
        ) as suggest,
        patch(
            "src.prediction.db.load_feature_exclusion_candidates", return_value=[]
        ) as load_candidates,
        patch("src.prediction.db.load_drift_summary") as load_summary,
    ):
        train.side_effect = _train
        mocks = {
            "train": train,
            "notify": notify,
            "suggest": suggest,
            "load_candidates": load_candidates,
        }

        def _run(fail: str):
            if fail != "none":
                mocks[fail].side_effect = RuntimeError(f"{fail} down")
            rows = _HEALTHY + _BAD
            load_summary.return_value = pd.DataFrame(rows)
            load_symbols.return_value = [
                SymbolTask(market=r["market"], symbol=r["symbol"])
                for r in rows
                if r["symbol"] != "NOTASK"
            ]
            run_daily_drift_check()
            return mocks

        yield _run


def _assert_retrain_and_record(mocks) -> None:
    """再学習の銘柄と順、日次の記録の数が、知らせが成功する回と同じ。"""
    trained = [c.args[0].symbol for c in mocks["train"].call_args_list]
    assert trained == _TRAINED
    mocks["notify"].assert_called_once()
    record = _read_record()
    assert {k: record[k] for k in _COUNTS} == _COUNTS
    dispositions = {s["symbol"]: s["disposition"] for s in record["triggered_symbols"]}
    assert [s for s, d in dispositions.items() if d == "retrained"] == ["OK", "BOTH"]


@pytest.mark.parametrize("fail", ["none", "notify"])
def test_retrain_notification_failure_keeps_retrain_and_record(job, caplog, fail):
    """再学習の前の知らせが例外を投げても、再学習と記録は知らせが成功する回と同じ。"""
    mocks = job(fail)
    _assert_retrain_and_record(mocks)
    # 後ろの特徴量除外の提案も、再学習に成功した銘柄で届けに行く
    assert [c.args for c in mocks["load_candidates"].call_args_list] == _RETRAINED
    mocks["suggest"].assert_called_once()
    logged = any(
        r.levelname == "ERROR" and "ドリフト通知失敗" in r.getMessage() for r in caplog.records
    )
    assert logged is (fail == "notify")


@pytest.mark.parametrize("fail", ["none", "load_candidates", "suggest"])
def test_feature_suggestion_failure_keeps_retrain_and_record(job, caplog, fail):
    """特徴量除外の提案の読み込みか知らせが例外を投げても、再学習と記録の数は落ちない。"""
    mocks = job(fail)
    _assert_retrain_and_record(mocks)
    if fail == "load_candidates":
        # 最初の銘柄で投げ、そこで提案の組み立てを止める
        assert [c.args for c in mocks["load_candidates"].call_args_list] == _RETRAINED[:1]
        mocks["suggest"].assert_not_called()
    else:
        assert [c.args for c in mocks["load_candidates"].call_args_list] == _RETRAINED
        mocks["suggest"].assert_called_once()
        (suggestions,) = mocks["suggest"].call_args.args
        assert [(s["market"], s["symbol"]) for s in suggestions] == _RETRAINED
    logged = any(
        r.levelname == "ERROR" and "特徴量除外提案通知失敗" in r.getMessage()
        for r in caplog.records
    )
    assert logged is (fail != "none")
