"""
バックテストによる仮の入れ替えの夜間ジョブ・通知・入口・週次との排他のテスト

モデルと結果の置き場は tmp_path に向ける。学習・評価・Discord は差し替える。
状態のファイル・入れ替え・戻し・見張りの判定は本物を使う。
"""

import json
import os
from contextlib import ExitStack
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from filelock import Timeout

from src.domain.types import SymbolTask
from src.orchestration.job_errors import NonRetryableJobError
from src.orchestration.jobs import backtest_promotion_job as job
from src.orchestration.jobs import backtest_promotion_watch as pw
from src.orchestration.scheduler_queue import SchedulerQueueManager
from src.prediction.backtest_promotion import state as st
from src.prediction.types import BacktestPromotionState, HoldoutEvaluation, WinDecision
from src.reporting.discord.notifications_model import (
    send_backtest_promotion_result as _real_send_result,
)
from src.reporting.discord.notifications_model import (
    send_backtest_promotion_rollback as _real_send_rollback,
)

_VERSION = "abc123def456"
_DATES = [pd.Timestamp("2026-10-06") + pd.Timedelta(days=i) for i in range(20)]
# 既定の production のファイルの更新時刻（取っておく日の先頭の日の UTC 0 時。#2957）
_PRODUCTION_TRAINED_TS = datetime(2026, 10, 6, tzinfo=ZoneInfo("UTC")).timestamp()
_CANDIDATE = {
    "n_baseline": 400,
    "hit_rate_minus_majority": 0.05,
    "mae": 0.010,
    "rank_corr": 0.10,
    "predicted_up_rate": 0.55,
}
_PRODUCTION = {
    "n_baseline": 400,
    "hit_rate_minus_majority": 0.02,
    "mae": 0.012,
    "rank_corr": 0.05,
    "predicted_up_rate": 0.99,
}


def _targets(n_jp: int, n_us: int = 3) -> list[SymbolTask]:
    """ウォッチリストの読み出しの差し替え。本物の config/watchlist.json を読まない。"""
    jp = [SymbolTask(market="jp", symbol=f"{i:04d}") for i in range(n_jp)]
    return jp + [SymbolTask(market="us", symbol=f"US{i}") for i in range(n_us)]


def _old_measure(
    old_hit: float | None,
    old_rc: float | None,
    reason: str | None = None,
    n_compared: int = 20,
) -> dict:
    """measure_old_production の結果の差し替え。new は同じ行の新しいモデルの物差し。"""
    measured = reason is None
    return {
        "n_watch_rows": 20,
        "n_compared": n_compared,
        "need_rows": 16.0,
        "old": (
            {"hit_rate_minus_majority": old_hit, "daily_rank_corr": old_rc} if measured else None
        ),
        "new": {"hit_rate_minus_majority": 0.0, "daily_rank_corr": -0.4} if measured else None,
        "reason": reason,
        "skipped": {},
    }


def _evaluation(won: bool = True, passed: bool = True) -> HoldoutEvaluation:
    reasons = [] if won else ["MAE が production より小さくない"]
    if not passed:
        reasons.append("道の一致の検査に落ちた")
    return HoldoutEvaluation(
        cutoff="2026-10-06",
        dates=[d.strftime("%Y-%m-%d") for d in _DATES],
        n_symbols=20,
        candidate=dict(_CANDIDATE),
        production=dict(_PRODUCTION),
        daily=[{"date": "2026-10-06", "candidate": 0.05, "production": 0.02, "diff": 0.03}],
        path_check={
            "compared": 50,
            "max_abs_diff": 0.0 if passed else 0.1,
            "passed": passed,
            "compared_by_market": {"jp": 25, "us": 25},
        },
        recorded_reference={"n_matched": 0, "direction_agreement": None, "median_ratio_diff": None},
        decision=WinDecision(won=not reasons, reasons=reasons),
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    """置き場を tmp_path に向け、学習・評価・通知を差し替える。"""
    models = tmp_path / "models"
    results = tmp_path / "results"
    unified = models / "unified"
    unified.mkdir(parents=True)
    results.mkdir()
    monkeypatch.setattr("src.utils.data_path_utils.get_models_dir", lambda: str(models))
    # 定義元の差し替えは、この間に初めて import した消費先に残るので環境変数で向ける
    monkeypatch.setenv("STOCKFIXER_RESULTS_DIR", str(results))
    for prod, cand in zip(st.SWAP_PRODUCTION_NAMES, st.CANDIDATE_NAMES):
        (unified / f"{prod}.joblib").write_bytes(f"old {prod}".encode())
        (unified / f"{cand}.joblib").write_bytes(f"new {prod}".encode())
        # production は取っておく日より前に学んだことにする（重なりの無い回。#2957）
        os.utime(unified / f"{prod}.joblib", (_PRODUCTION_TRAINED_TS, _PRODUCTION_TRAINED_TS))

    mocks = {
        "train": MagicMock(),
        "evaluate": MagicMock(return_value=_evaluation()),
        "result": MagicMock(return_value=True),
        "swap": MagicMock(return_value=True),
        "rollback": MagicMock(return_value=True),
        "waiting": MagicMock(return_value=True),
        "accuracy": MagicMock(return_value=pd.DataFrame()),
        "targets": MagicMock(return_value=_targets(2)),
        # 同じ5日の旧 production の物差し。既定は旧 production のほうが良い
        "old_production": MagicMock(return_value=_old_measure(0.1, 0.5)),
        "stale": MagicMock(return_value=True),
    }
    monkeypatch.setattr(job, "prediction_code_version", lambda: _VERSION)
    # 特徴量の中身を決めるコードの版（#2014）。既定では予想の版と同じ値にする
    monkeypatch.setattr(job, "features_code_version", lambda: _VERSION, raising=False)
    monkeypatch.setattr(job, "latest_holdout_dates", lambda: list(_DATES))
    monkeypatch.setattr(job, "train_unified_model", mocks["train"])
    monkeypatch.setattr(job, "load_unified_model", lambda name: f"model:{name}")
    monkeypatch.setattr(job, "evaluate_holdout", mocks["evaluate"])
    monkeypatch.setattr(pw, "load_prediction_accuracy", mocks["accuracy"])
    monkeypatch.setattr(pw, "load_target_symbols", mocks["targets"])
    monkeypatch.setattr(pw, "measure_old_production", mocks["old_production"])
    nm = "src.reporting.discord.notifications_model"
    monkeypatch.setattr(f"{nm}.send_backtest_promotion_result", mocks["result"])
    monkeypatch.setattr(f"{nm}.send_backtest_promotion_swap", mocks["swap"])
    monkeypatch.setattr(f"{nm}.send_backtest_promotion_rollback", mocks["rollback"])
    monkeypatch.setattr(
        "src.reporting.discord.notifications_backtest_watch.send_backtest_promotion_watch_waiting",
        mocks["waiting"],
    )
    monkeypatch.setattr(
        "src.reporting.discord.notifications_backtest_watch.send_backtest_promotion_stale_features",
        mocks["stale"],
        raising=False,
    )
    mocks["unified"] = unified
    mocks["results"] = results / "backtest_promotion"
    # 既定では stock_features は今の版で作り直し済み
    st.save_features_version(_VERSION)
    return mocks


def _result_files(env) -> list:
    folder = env["results"]
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.glob("*.json") if p.name not in ("state.json", "features_version.json")
    )


def _read_json(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _watch(backups: list[str]) -> dict:
    return {
        "version": "oldver000000",
        "swapped_at": "2026-10-01T22:30:00+09:00",
        "swap_date": "2026-10-01",
        "backups": backups,
        "backtest_candidate": dict(_CANDIDATE),
        "backtest_old_production": {"hit_rate_minus_majority": 0.02, "rank_corr": 0.05},
    }


def _scored_rows(n_days: int, predicted: list[float], actual: list[float]) -> pd.DataFrame:
    """swap_date の後の n_days 日ぶんの採点済みの行（日ごとに同じ predicted/actual）。"""
    rows = []
    for i in range(n_days):
        day = (pd.Timestamp("2026-10-02") + pd.Timedelta(days=i)).strftime("%Y%m%d")
        for j, (p, a) in enumerate(zip(predicted, actual)):
            rows.append(
                {
                    "market": "jp",
                    "symbol": f"{j:04d}",
                    "predicted_at": f"{day}_073000",
                    "predicted_ratio": p,
                    "actual_ratio": a,
                }
            )
    # swap より前の回と、まだ採点されていない回は数えない
    rows.append(
        {
            "market": "jp",
            "symbol": "0000",
            "predicted_at": "20260930_073000",
            "predicted_ratio": 0.01,
            "actual_ratio": 0.01,
        }
    )
    rows.append(
        {
            "market": "jp",
            "symbol": "0000",
            "predicted_at": "20261030_073000",
            "predicted_ratio": 0.01,
            "actual_ratio": None,
        }
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 評価するかどうか
# ---------------------------------------------------------------------------


def test_stale_features_skip_without_marking_version(env):
    st.save_features_version("oldcode00000")

    result = job.run_backtest_promotion()

    assert result["outcome"] == "skipped"
    assert result["reason"] == "特徴量がまだ今のコードで作り直されていない"
    assert result["features_version"] == "oldcode00000"
    assert result["result_path"] is None
    assert st.load_state().last_evaluated_version is None
    env["train"].assert_not_called()
    env["result"].assert_not_called()
    assert _result_files(env) == []


def test_missing_features_marker_skips(env):
    (env["results"] / "features_version.json").unlink()

    result = job.run_backtest_promotion()

    assert result["outcome"] == "skipped"
    assert result["reason"] == "特徴量がまだ今のコードで作り直されていない"
    assert st.load_state().last_evaluated_version is None
    env["train"].assert_not_called()


def test_features_marker_equal_to_version_evaluates(env):
    result = job.run_backtest_promotion()

    assert result["outcome"] == "won"
    assert result["features_version"] == _VERSION
    env["train"].assert_called()


def test_force_evaluates_with_stale_features(env):
    st.save_features_version("oldcode00000")

    result = job.run_backtest_promotion(force=True)

    assert result["outcome"] == "won"
    env["train"].assert_called()


def test_non_feature_code_change_does_not_skip(env, monkeypatch):
    """特徴量に関わらないコードだけが変わった版は、朝の印と特徴量の版が合えば比べる（#2014）"""
    monkeypatch.setattr(job, "features_code_version", lambda: "feat00000000", raising=False)
    st.save_features_version("feat00000000")

    result = job.run_backtest_promotion()

    assert result["outcome"] == "won"
    assert result["version"] == _VERSION
    assert result["features_version"] == "feat00000000"
    assert st.load_state().last_evaluated_version == _VERSION
    env["train"].assert_called()


def test_feature_code_change_still_waits_for_rebuild(env, monkeypatch):
    """特徴量のコードが変わった版は、今までどおり朝の作り直しを待って飛ぶ（#2014）"""
    monkeypatch.setattr(job, "features_code_version", lambda: "featnew00000", raising=False)
    st.save_features_version("featold00000")

    result = job.run_backtest_promotion()

    assert result["outcome"] == "skipped"
    assert result["reason"] == "特徴量がまだ今のコードで作り直されていない"
    assert st.load_state().last_evaluated_version is None
    env["train"].assert_not_called()


_JST = ZoneInfo("Asia/Tokyo")


def _write_marker(version: str, written_at: datetime) -> None:
    """特徴量の版の印を、書いた時刻を決めて置く（#2086）。"""
    path = st._features_version_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": version, "written_at": written_at.isoformat()}), encoding="utf-8"
    )


def _night(monkeypatch, year: int, month: int, day: int) -> None:
    """夜間のジョブの今を、その日の 22:00 JST にする。"""
    monkeypatch.setattr(job, "now_jst", lambda: datetime(year, month, day, 22, 0, tzinfo=_JST))


@pytest.fixture
def stale_after_daily_run(env, monkeypatch):
    """印が古いまま、印の後に平日の日次の道が走った状態（日次の道が印を書けなかった、#2086）。"""
    _write_marker("oldcode00000", datetime(2026, 11, 16, 7, 39, tzinfo=_JST))
    _night(monkeypatch, 2026, 11, 17)
    return env


def test_weekend_and_holiday_wait_for_next_daily_run_is_not_alerted(env, monkeypatch):
    """金曜の朝に印を書き金曜の昼に特徴量のコードが変わった。週末と祝日の夜は (b) にしない（#2086）"""
    monkeypatch.setattr(job, "features_code_version", lambda: "featnew00000", raising=False)
    _write_marker("featold00000", datetime(2026, 11, 20, 7, 39, tzinfo=_JST))

    # 金曜・土曜・日曜・月曜（勤労感謝の日）の夜
    results = []
    notices = []
    for day in (20, 21, 22, 23):
        _night(monkeypatch, 2026, 11, day)
        results.append(job.run_backtest_promotion())
        notices.append(env["stale"].call_count)
    assert notices == [0, 0, 0, 0]
    for result in results:
        assert result["outcome"] == "skipped"
        assert result["reason"] == "特徴量がまだ今のコードで作り直されていない"
        assert result.get("stale_features_cause") == "wait_next_daily_run"
        assert result.get("next_daily_run") == "2026-11-24T07:30:00+09:00"
    assert st.load_state().stale_features_skips == 0
    assert st.load_state().last_evaluated_version is None
    env["train"].assert_not_called()


def test_daily_run_without_marker_two_nights_alerts_as_failure(env, monkeypatch):
    """週明けの日次の道が走ったのに印を書けない晩が2晩続くと (b) の知らせを出す（#2086）"""
    monkeypatch.setattr(job, "features_code_version", lambda: "featnew00000", raising=False)
    _write_marker("featold00000", datetime(2026, 11, 20, 7, 39, tzinfo=_JST))

    _night(monkeypatch, 2026, 11, 24)
    first = job.run_backtest_promotion()
    assert first["stale_features_cause"] == "daily_run_without_marker"
    assert first["stale_features_nights"] == 1
    env["stale"].assert_not_called()

    _night(monkeypatch, 2026, 11, 25)
    second = job.run_backtest_promotion()
    assert second["stale_features_cause"] == "daily_run_without_marker"
    assert second["stale_features_nights"] == 2
    env["stale"].assert_called_once()


def test_wait_night_resets_failure_count(env, monkeypatch):
    """印が書かれた後の待ちの夜は、前の (b) の晩の数を0に戻す（#2086）"""
    st.save_state(BacktestPromotionState(stale_features_skips=1))
    monkeypatch.setattr(job, "features_code_version", lambda: "featnew00000", raising=False)
    _write_marker("featold00000", datetime(2026, 11, 20, 7, 39, tzinfo=_JST))
    _night(monkeypatch, 2026, 11, 20)

    result = job.run_backtest_promotion()

    assert result["stale_features_cause"] == "wait_next_daily_run"
    assert st.load_state().stale_features_skips == 0
    env["stale"].assert_not_called()


def test_stale_features_two_nights_warns_and_notifies(stale_after_daily_run, caplog):
    """特徴量の待ちで2晩続けて飛んだら WARNING と知らせを出す。1晩目は出さない（#2014）"""
    env = stale_after_daily_run

    with caplog.at_level("WARNING"):
        first = job.run_backtest_promotion()
    assert first["outcome"] == "skipped"
    assert first.get("stale_features_nights") == 1
    env["stale"].assert_not_called()
    assert not [r for r in caplog.records if "続けて飛んだ" in r.getMessage()]

    with caplog.at_level("WARNING"):
        second = job.run_backtest_promotion()
    assert second["outcome"] == "skipped"
    assert second["stale_features_nights"] == 2
    env["stale"].assert_called_once()
    warned = [r for r in caplog.records if "続けて飛んだ" in r.getMessage()]
    assert len(warned) == 1 and warned[0].levelname == "WARNING"
    # 評価の結果の知らせは出さない（比べていない）
    env["result"].assert_not_called()


def test_stale_features_count_resets_after_features_catch_up(stale_after_daily_run):
    """印が今の版に追いついて比べた夜に、続けて飛んだ数を0に戻す（#2014）"""
    job.run_backtest_promotion()
    job.run_backtest_promotion()
    assert st.load_state().stale_features_skips == 2

    st.save_features_version(_VERSION)
    result = job.run_backtest_promotion()

    assert result["outcome"] == "won"
    assert st.load_state().stale_features_skips == 0


def test_stale_features_notify_failure_does_not_fail_job(stale_after_daily_run):
    env = stale_after_daily_run
    env["stale"].side_effect = RuntimeError("discord down")

    job.run_backtest_promotion()
    result = job.run_backtest_promotion()

    assert result["outcome"] == "skipped"
    assert result["stale_features_nights"] == 2


def test_result_records_code_version_scope(env):
    result = job.run_backtest_promotion()

    saved = _read_json(result["result_path"])
    assert saved["version_scope"] == ["src/prediction", "src/market_data", "config/settings.py"]


def test_same_version_is_not_reevaluated(env):
    st.save_state(BacktestPromotionState(last_evaluated_version=_VERSION))

    result = job.run_backtest_promotion()

    assert result["outcome"] == "skipped"
    env["train"].assert_not_called()
    env["result"].assert_not_called()
    assert _result_files(env) == []


def test_rolled_back_version_is_not_reevaluated_without_force(env):
    st.save_state(BacktestPromotionState(rolled_back_versions=[_VERSION]))

    result = job.run_backtest_promotion()

    assert result["outcome"] == "skipped"
    env["train"].assert_not_called()


def test_force_on_rolled_back_version_evaluates_but_never_swaps(env):
    st.save_state(BacktestPromotionState(rolled_back_versions=[_VERSION]))

    result = job.run_backtest_promotion(force=True)

    assert result["outcome"] == "won"
    assert result["swapped"] is False
    assert result["swap_blocked_reason"]
    assert (env["unified"] / "UnifiedStockXGBoost.joblib").read_bytes() == (
        b"old UnifiedStockXGBoost"
    )
    assert st.load_state().watch is None
    env["swap"].assert_not_called()


def test_force_reevaluates_same_version(env):
    st.save_state(BacktestPromotionState(last_evaluated_version=_VERSION))

    result = job.run_backtest_promotion(force=True)

    assert result["outcome"] == "won"
    assert env["train"].call_count == 2


def test_active_watch_blocks_evaluation_even_with_force(env):
    st.save_state(BacktestPromotionState(watch=_watch([])))
    env["accuracy"].return_value = _scored_rows(2, [0.01], [0.01])

    result = job.run_backtest_promotion(force=True)

    assert result["outcome"] == "skipped"
    env["train"].assert_not_called()


# ---------------------------------------------------------------------------
# 学習と評価
# ---------------------------------------------------------------------------


def test_candidate_trained_with_cutoff_and_without_saved_selection(env):
    job.run_backtest_promotion()

    calls = env["train"].call_args_list
    assert [c.kwargs["model_type"] for c in calls] == ["XGBoostModel", "LightGBMModel"]
    assert [c.kwargs["model_name"] for c in calls] == st.CANDIDATE_NAMES
    for c in calls:
        assert c.kwargs["train_end_date"] == _DATES[0]
        assert c.kwargs["apply_saved_exclusions"] is False
        assert c.kwargs["save_selection"] is False


def test_evaluate_holdout_gets_candidate_under_production_names(env):
    from src.prediction.predict_unified import predict_with_unified_model

    job.run_backtest_promotion()

    kwargs = env["evaluate"].call_args.kwargs
    assert kwargs["cutoff_dates"] == _DATES
    assert kwargs["candidate_models"] == [
        ("UnifiedStockXGBoost", "model:UnifiedStockXGBoost_candidate"),
        ("UnifiedStockLightGBM", "model:UnifiedStockLightGBM_candidate"),
    ]
    assert kwargs["production_models"] == [
        ("UnifiedStockXGBoost", "model:UnifiedStockXGBoost"),
        ("UnifiedStockLightGBM", "model:UnifiedStockLightGBM"),
    ]
    assert kwargs["live_predict"] is predict_with_unified_model


def test_win_swaps_and_starts_watch(env):
    result = job.run_backtest_promotion()

    assert result["outcome"] == "won"
    assert result["swapped"] is True
    assert (env["unified"] / "UnifiedStockXGBoost.joblib").read_bytes() == (
        b"new UnifiedStockXGBoost"
    )
    assert (env["unified"] / "UnifiedStockLightGBM.joblib").read_bytes() == (
        b"new UnifiedStockLightGBM"
    )
    state = st.load_state()
    assert state.last_evaluated_version == _VERSION
    watch = state.watch
    assert watch["version"] == _VERSION
    assert watch["backups"] == result["backups"]
    assert len(watch["backups"]) == 2
    assert all(os.path.exists(p) for p in watch["backups"])
    assert watch["backtest_candidate"] == _CANDIDATE
    assert watch["backtest_old_production"] == _PRODUCTION
    assert watch["swap_date"] == watch["swapped_at"][:10]

    files = _result_files(env)
    assert len(files) == 1
    assert files[0].name == os.path.basename(result["result_path"])
    data = _read_json(files[0])
    assert data["outcome"] == "won"
    assert data["swapped"] is True
    assert data["cutoff"] == "2026-10-06"
    assert data["evaluation"]["decision"]["won"] is True
    assert data["evaluation"]["path_check"]["passed"] is True
    assert data["evaluation"]["cutoff"] == "2026-10-06"
    # 評価の中身はジョブのキーを上書きしない
    assert data["outcome"] == "won" and data["dates"] == result["dates"]
    assert data["backups"] == result["backups"]
    env["result"].assert_called_once()
    env["swap"].assert_called_once()
    env["rollback"].assert_not_called()


def test_write_result_failure_still_notifies_swap_and_result(env, monkeypatch, caplog):
    """結果の JSON を書けなくても、入れ替えと評価の結果を知らせ、ジョブを落とさない（#2657）。"""
    monkeypatch.setattr(job, "write_json_atomic", MagicMock(side_effect=OSError("disk full")))

    with caplog.at_level("ERROR"):
        result = job.run_backtest_promotion()

    assert result["outcome"] == "won"
    assert result["swapped"] is True
    assert result["result_path"] is None
    assert st.load_state().watch is not None
    env["result"].assert_called_once()
    env["swap"].assert_called_once()
    assert env["swap"].call_args.args[0]["result_path"] is None
    assert any(
        r.levelname == "ERROR" and r.exc_info and "結果の JSON" in r.getMessage()
        for r in caplog.records
    )
    # 勝ちの回は記録の失敗でもスケジューラの失敗にしない
    job.raise_if_backtest_promotion_failed(result)


def test_result_file_is_named_by_jst_timestamp(env):
    result = job.run_backtest_promotion()

    name = os.path.basename(result["result_path"])
    assert len(name) == len("YYYYMMDD_HHMMSS.json")
    assert name[8] == "_" and name.endswith(".json")
    assert result["started_at"].endswith("+09:00")


def test_dry_run_never_swaps(env):
    result = job.run_backtest_promotion(dry_run=True)

    assert result["outcome"] == "won"
    assert result["swapped"] is False
    assert (env["unified"] / "UnifiedStockXGBoost.joblib").read_bytes() == (
        b"old UnifiedStockXGBoost"
    )
    state = st.load_state()
    assert state.watch is None
    assert state.last_evaluated_version is None
    data = _read_json(_result_files(env)[0])
    assert data["dry_run"] is True
    env["swap"].assert_not_called()


def test_loss_marks_version_and_notifies(env):
    env["evaluate"].return_value = _evaluation(won=False)

    result = job.run_backtest_promotion()

    assert result["outcome"] == "lost"
    assert result["swapped"] is False
    assert st.load_state().last_evaluated_version == _VERSION
    assert env["result"].call_args[0][0]["outcome"] == "lost"
    env["swap"].assert_not_called()


def test_path_check_failure_is_not_comparable(env):
    env["evaluate"].return_value = _evaluation(won=True, passed=False)

    result = job.run_backtest_promotion()

    assert result["outcome"] == "not_comparable"
    assert result["swapped"] is False
    assert st.load_state().last_evaluated_version == _VERSION
    assert env["result"].call_args[0][0]["outcome"] == "not_comparable"


def test_path_check_that_compared_nothing_is_failure_and_version_not_marked(env):
    st.save_state(BacktestPromotionState(last_evaluated_version="previous0000"))
    evaluation = _evaluation(won=False, passed=False)
    evaluation.path_check = {"compared": 0, "max_abs_diff": None, "passed": False}
    env["evaluate"].return_value = evaluation

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert result["swapped"] is False
    assert st.load_state().last_evaluated_version == "previous0000"
    assert env["result"].call_args[0][0]["outcome"] == "failed"
    assert _read_json(result["result_path"])["evaluation"]["path_check"]["compared"] == 0


def test_no_jp_compared_is_failure_without_swap_and_version_not_marked(env):
    # us が通っていても、発注する市場の jp を確かめられなかった回は入れ替えず次の夜にやり直す
    st.save_state(BacktestPromotionState(last_evaluated_version="previous0000"))
    evaluation = _evaluation(won=True, passed=True)
    evaluation.path_check = {
        "compared": 25,
        "max_abs_diff": 0.0,
        "passed": False,
        "compared_by_market": {"jp": 0, "us": 25},
        "skipped_by_reason": {"live_none": 25},
    }
    env["evaluate"].return_value = evaluation

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert "jp" in result["reason"]
    assert result["swapped"] is False
    env["swap"].assert_not_called()
    assert st.load_state().last_evaluated_version == "previous0000"
    saved = _read_json(result["result_path"])["evaluation"]["path_check"]
    assert saved["compared_by_market"] == {"jp": 0, "us": 25}
    assert saved["skipped_by_reason"] == {"live_none": 25}


_JP_SHORTFALLS = [
    "発注する市場 jp の比べられた行が足りない（20 行、見込み 40 行、必要 32 以上）",
    "発注する市場 jp の行のある銘柄が足りない（1 銘柄、全 5 銘柄、必要 4 以上）",
    "発注する市場 jp の行のある営業日が足りない（4 日、東証の営業日 18 日、必要 14.4 以上）",
]


def _jp_short_evaluation(shortfall: str, won: bool = True, passed: bool = True):
    """jp の線に落ちた評価。勝ちにならないので decision は負けの形にする。"""
    evaluation = _evaluation(won=won, passed=passed)
    evaluation.required_market_shortfalls = [shortfall]
    evaluation.decision = WinDecision(won=False, reasons=evaluation.decision.reasons + [shortfall])
    return evaluation


@pytest.mark.parametrize("shortfall", _JP_SHORTFALLS, ids=["行", "銘柄", "営業日"])
def test_jp_line_shortfall_is_failure_and_version_not_marked(env, shortfall):
    # jp のデータが欠けた夜は比べていないので、負けと記録せず次の夜に比べ直す
    st.save_state(BacktestPromotionState(last_evaluated_version="previous0000"))
    env["evaluate"].return_value = _jp_short_evaluation(shortfall)

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert result["reason"] == shortfall
    assert result["swapped"] is False
    env["swap"].assert_not_called()
    assert st.load_state().last_evaluated_version == "previous0000"
    assert env["result"].call_args[0][0]["outcome"] == "failed"
    saved = _read_json(result["result_path"])["evaluation"]
    assert saved["required_market_shortfalls"] == [shortfall]


def test_jp_line_shortfall_is_failure_even_if_the_ruler_also_lost(env):
    # 物差しの負けは jp が欠けたままの行で出た数字なので、版を記録する理由にしない
    st.save_state(BacktestPromotionState(last_evaluated_version="previous0000"))
    env["evaluate"].return_value = _jp_short_evaluation(_JP_SHORTFALLS[0], won=False)

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert "MAE が production より小さくない" in result["reason"]
    assert st.load_state().last_evaluated_version == "previous0000"


def test_jp_line_shortfall_is_compared_again_the_next_night(env):
    env["evaluate"].return_value = _jp_short_evaluation(_JP_SHORTFALLS[0])
    assert job.run_backtest_promotion()["outcome"] == "failed"

    env["evaluate"].return_value = _evaluation(won=True)
    result = job.run_backtest_promotion()

    assert result["outcome"] == "won"
    assert result["swapped"] is True
    assert st.load_state().last_evaluated_version == _VERSION


def test_path_check_failure_stays_not_comparable_with_jp_line_shortfall(env):
    env["evaluate"].return_value = _jp_short_evaluation(_JP_SHORTFALLS[0], passed=False)

    result = job.run_backtest_promotion()

    assert result["outcome"] == "not_comparable"
    assert st.load_state().last_evaluated_version == _VERSION


def test_loss_over_the_jp_line_stays_lost_whatever_the_reason_says(env):
    # 見分けるのは欄であり、文の中身ではない。全市場の線に落ちた回もここに入る
    evaluation = _evaluation(won=False)
    evaluation.decision = WinDecision(won=False, reasons=_JP_SHORTFALLS[:1])
    env["evaluate"].return_value = evaluation

    result = job.run_backtest_promotion()

    assert result["outcome"] == "lost"
    assert st.load_state().last_evaluated_version == _VERSION


def test_failure_is_not_recorded_as_loss_and_version_not_marked(env):
    st.save_state(BacktestPromotionState(last_evaluated_version="previous0000"))
    env["train"].side_effect = RuntimeError("stock_features が空")

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert "stock_features が空" in result["error"]
    assert st.load_state().last_evaluated_version == "previous0000"
    data = _read_json(_result_files(env)[0])
    assert data["outcome"] == "failed"
    assert "stock_features が空" in data["error"]
    sent = env["result"].call_args[0][0]
    assert sent["outcome"] == "failed"
    env["evaluate"].assert_not_called()


def test_evaluation_error_is_failure(env):
    env["evaluate"].side_effect = ValueError("候補と production の予想がそろった行が無い")

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert st.load_state().last_evaluated_version is None


def test_swap_error_is_failure_and_version_not_marked(env, monkeypatch):
    monkeypatch.setattr(job, "swap_in_candidate", MagicMock(side_effect=OSError("disk full")))

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert result["swapped"] is False
    state = st.load_state()
    assert state.last_evaluated_version is None
    assert state.watch is None
    env["swap"].assert_not_called()


def test_state_save_failure_after_swap_undoes_swap(env, monkeypatch):
    monkeypatch.setattr(job, "save_state", MagicMock(side_effect=OSError("state を書けない")))

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert result["swapped"] is False
    assert result["swap_undone"] is True
    assert "state を書けない" in result["error"]
    for prod in st.SWAP_PRODUCTION_NAMES:
        assert (env["unified"] / f"{prod}.joblib").read_bytes() == f"old {prod}".encode()
    state = st.load_state()
    assert state.last_evaluated_version is None
    assert state.watch is None
    env["swap"].assert_not_called()
    assert env["result"].call_args[0][0]["outcome"] == "failed"
    assert _read_json(_result_files(env)[0])["swap_undone"] is True


def test_state_save_and_restore_failure_reports_both(env, monkeypatch):
    monkeypatch.setattr(job, "save_state", MagicMock(side_effect=OSError("state を書けない")))
    monkeypatch.setattr(job, "restore_backups", MagicMock(side_effect=OSError("戻せない")))

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert result["swapped"] is True
    assert result["swap_undone"] is False
    assert "state を書けない" in result["error"] and "戻せない" in result["error"]
    assert "候補のまま" in result["reason"]
    assert len(result["backups"]) == 2
    assert st.load_state().last_evaluated_version is None
    env["swap"].assert_not_called()
    sent = env["result"].call_args[0][0]
    assert sent["restore_error"] and sent["backups"] == result["backups"]


def _backup_names(unified) -> list[str]:
    from src.prediction.challenger_window import _backup_changed_at
    from src.prediction.shadow_evaluation import _UNIFIED_PRODUCTION_NAMES

    return sorted(
        name
        for name in os.listdir(unified)
        if _backup_changed_at(name, _UNIFIED_PRODUCTION_NAMES) is not None
    )


def test_undone_swap_leaves_no_backups_and_keeps_changed_at(env, monkeypatch):
    """入れ替えを戻せたら、入れ替えと戻しの写しは残らず、変わり目もジョブの前のまま（#3195）"""
    from src.prediction.challenger_window import current_production_changed_at

    before = current_production_changed_at()
    names_before = _backup_names(env["unified"])
    monkeypatch.setattr(job, "save_state", MagicMock(side_effect=OSError("state を書けない")))

    result = job.run_backtest_promotion()

    assert result["swap_undone"] is True
    for prod in st.SWAP_PRODUCTION_NAMES:
        assert (env["unified"] / f"{prod}.joblib").read_bytes() == f"old {prod}".encode()
    assert _backup_names(env["unified"]) == names_before
    assert current_production_changed_at() == before


def test_failed_undo_keeps_swap_backups_counted(env, monkeypatch):
    """戻しに失敗したら、入れ替えの写しは残り、変わり目に数える（#3195）"""
    from src.prediction.challenger_window import _backup_changed_at, current_production_changed_at
    from src.prediction.shadow_evaluation import _UNIFIED_PRODUCTION_NAMES

    # 本番は候補のまま残るので、写しの名前の時刻だけを測るよう候補の更新時刻を古くする
    for cand in st.CANDIDATE_NAMES:
        os.utime(env["unified"] / f"{cand}.joblib", (_PRODUCTION_TRAINED_TS,) * 2)
    before = current_production_changed_at()
    monkeypatch.setattr(job, "save_state", MagicMock(side_effect=OSError("state を書けない")))
    monkeypatch.setattr(job, "restore_backups", MagicMock(side_effect=OSError("戻せない")))

    result = job.run_backtest_promotion()

    assert result["swap_undone"] is False
    left = _backup_names(env["unified"])
    assert sorted(os.path.basename(b) for b in result["backups"]) == left
    for backup in result["backups"]:
        assert os.path.exists(backup)
    after = current_production_changed_at()
    assert after != before
    assert after == max(_backup_changed_at(n, _UNIFIED_PRODUCTION_NAMES) for n in left)


def test_result_notification_warns_when_restore_failed():
    from src.reporting.discord import notifications_model as nm

    result = {
        "outcome": "failed",
        "reason": "入れ替えた後に状態を保存できず、戻しにも失敗した。production が候補のままの恐れ",
        "error": "OSError: state を書けない\n戻しの失敗: OSError: 戻せない",
        "restore_error": "OSError: 戻せない",
        "backups": ["/m/UnifiedStockXGBoost_20261103_220000.joblib"],
        "result_path": "/r/x.json",
    }
    spec, fields = _sent(MagicMock(return_value=True), nm.send_backtest_promotion_result, result)
    assert "失敗" in spec.title
    warn = [f for f in fields if "候補のまま" in f["name"]]
    assert warn and "UnifiedStockXGBoost_20261103_220000" in warn[0]["value"]
    assert any("戻せない" in f["value"] for f in fields)


def test_unreadable_state_is_failure_and_notified(env, monkeypatch):
    monkeypatch.setattr(job, "load_state", MagicMock(side_effect=ValueError("壊れた JSON")))

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert "壊れた JSON" in result["error"]
    assert st.unified_model_lock().is_locked is False
    env["result"].assert_called_once()
    env["train"].assert_not_called()


def test_lock_timeout_is_skipped_and_notified_once(env, monkeypatch):
    lock = MagicMock()
    lock.acquire.side_effect = Timeout("lock")
    monkeypatch.setattr(job, "unified_model_lock", lambda timeout_s: lock)

    result = job.run_backtest_promotion()

    assert result["outcome"] == "skipped"
    assert result["lock_timeout"] is True
    env["train"].assert_not_called()
    env["result"].assert_called_once()
    assert len(_result_files(env)) == 1
    lock.release.assert_not_called()


def test_runs_inside_unified_model_lock(env):
    seen = []
    env["train"].side_effect = lambda **kw: seen.append(st.unified_model_lock().is_locked)

    job.run_backtest_promotion()

    assert seen == [True, True]
    assert st.unified_model_lock().is_locked is False


def test_notification_failure_does_not_break_the_job(env):
    env["result"].side_effect = RuntimeError("webhook down")

    result = job.run_backtest_promotion()

    assert result["outcome"] == "won"
    assert st.load_state().last_evaluated_version == _VERSION


# ---------------------------------------------------------------------------
# 見張り
# ---------------------------------------------------------------------------


def _swapped_env(env):
    """入れ替えた後の状態を作る（本番は新しい中身、写しは古い中身）。"""
    backups = st.swap_in_candidate()
    st.save_state(BacktestPromotionState(last_evaluated_version=_VERSION, watch=_watch(backups)))
    return backups


def test_watch_waits_until_five_scored_days(env):
    _swapped_env(env)
    env["accuracy"].return_value = _scored_rows(4, [0.01, 0.02], [-0.01, 0.02])

    result = job.run_backtest_promotion()

    assert result["outcome"] == "skipped"
    assert result["watch"]["judged"] is False
    assert result["watch"]["scored_days"] == 4
    assert st.load_state().watch is not None
    env["rollback"].assert_not_called()
    env["train"].assert_not_called()
    assert _result_files(env) == []


def test_watch_rolls_back_and_records_version(env):
    _swapped_env(env)
    # 全部上がる予想で、実際とは逆の順位 → 見張りに当たり、旧 production のほうが良い
    predicted = [0.01, 0.02, 0.03, 0.04]
    actual = [0.02, 0.01, -0.01, -0.02]
    env["accuracy"].return_value = _scored_rows(6, predicted, actual)

    result = job.run_backtest_promotion()

    watch = result["watch"]
    assert watch["judged"] is True
    assert watch["scored_days"] == 6
    assert watch["rolled_back"] is True
    assert watch["triggered"]
    assert (env["unified"] / "UnifiedStockXGBoost.joblib").read_bytes() == (
        b"old UnifiedStockXGBoost"
    )
    state = st.load_state()
    assert state.watch is None
    assert "oldver000000" in state.rolled_back_versions
    env["rollback"].assert_called_once()
    assert env["rollback"].call_args[0][0]["watch"]["rolled_back"] is True
    data = _read_json(_result_files(env)[0])
    assert data["watch"]["rolled_back"] is True
    # 見張りに使うのは swap の後の採点済みの日の、最初の5日
    assert watch["live"]["n_baseline"] == 5 * len(predicted)
    env["train"].assert_not_called()


def test_watch_triggered_but_old_worse_keeps_model_and_notifies(env):
    backups = _swapped_env(env)
    env["old_production"].return_value = _old_measure(-0.5, -0.9)
    env["accuracy"].return_value = _scored_rows(
        5, [0.01, 0.02, 0.03, 0.04], [0.02, 0.01, -0.01, -0.02]
    )

    result = job.run_backtest_promotion()

    watch = result["watch"]
    assert watch["judged"] is True
    assert watch["triggered"]
    assert watch["old_is_better"] is False
    assert watch["rolled_back"] is False
    assert (env["unified"] / "UnifiedStockXGBoost.joblib").read_bytes() == (
        b"new UnifiedStockXGBoost"
    )
    state = st.load_state()
    assert state.watch is None
    assert state.rolled_back_versions == []
    assert all(os.path.exists(p) for p in backups)
    env["rollback"].assert_called_once()
    assert len(_result_files(env)) == 1


_TRIGGERING = ([0.01, 0.02, 0.03, 0.04], [0.02, 0.01, -0.01, -0.02])


def test_watch_keeps_new_model_when_old_is_worse_on_the_same_five_days(env):
    """取っておいた20日の旧 production が良くても、同じ5日の旧 production が悪ければ戻さない。"""
    backups = _swapped_env(env)
    # 取っておいた20日の旧 production は新しいモデルの5日より良い（直す前はこれで戻した）
    assert st.load_state().watch["backtest_old_production"]["hit_rate_minus_majority"] == 0.02
    env["old_production"].return_value = _old_measure(-0.2, -0.6)
    env["accuracy"].return_value = _scored_rows(5, *_TRIGGERING)

    watch = job.run_backtest_promotion()["watch"]

    assert watch["judged"] is True
    assert watch["triggered"]
    assert watch["old_is_better"] is False
    assert watch["rolled_back"] is False
    assert (env["unified"] / "UnifiedStockXGBoost.joblib").read_bytes() == (
        b"new UnifiedStockXGBoost"
    )
    assert st.load_state().rolled_back_versions == []
    assert watch["old_production"]["old"]["hit_rate_minus_majority"] == -0.2
    assert watch["compared_rows"] == 20
    # 旧 production の写しと、同じ5日の行を渡す
    called_backups, called_rows = env["old_production"].call_args[0]
    assert called_backups == backups
    assert len(called_rows) == 5 * 4


def test_watch_rolls_back_when_old_is_better_on_the_same_five_days(env):
    _swapped_env(env)
    env["old_production"].return_value = _old_measure(0.05, 0.3)
    env["accuracy"].return_value = _scored_rows(5, *_TRIGGERING)

    watch = job.run_backtest_promotion()["watch"]

    assert watch["old_is_better"] is True
    assert watch["rolled_back"] is True
    assert watch["compared_rows"] == 20
    assert (env["unified"] / "UnifiedStockXGBoost.joblib").read_bytes() == (
        b"old UnifiedStockXGBoost"
    )
    assert "oldver000000" in st.load_state().rolled_back_versions


def test_watch_does_not_roll_back_when_old_production_cannot_be_measured(env):
    _swapped_env(env)
    env["old_production"].return_value = _old_measure(
        None, None, reason="旧 production の写しが読めない", n_compared=0
    )
    env["accuracy"].return_value = _scored_rows(5, *_TRIGGERING)

    watch = job.run_backtest_promotion()["watch"]

    assert watch["judged"] is True
    assert watch["triggered"]
    assert watch["rolled_back"] is False
    assert watch["compared_rows"] == 0
    assert "旧 production の写しが読めない" in watch["note"]
    assert (env["unified"] / "UnifiedStockXGBoost.joblib").read_bytes() == (
        b"new UnifiedStockXGBoost"
    )
    state = st.load_state()
    assert state.watch is None
    assert state.rolled_back_versions == []


def test_watch_rollback_then_state_save_failure_keeps_rollback_in_result(env, monkeypatch):
    backups = _swapped_env(env)
    env["accuracy"].return_value = _scored_rows(
        5, [0.01, 0.02, 0.03, 0.04], [0.02, 0.01, -0.01, -0.02]
    )
    monkeypatch.setattr(pw, "save_state", MagicMock(side_effect=OSError("state を書けない")))

    result = job.run_backtest_promotion()

    # 本番は旧モデルに戻っている
    for prod in st.SWAP_PRODUCTION_NAMES:
        assert (env["unified"] / f"{prod}.joblib").read_bytes() == f"old {prod}".encode()
    watch = result["watch"]
    assert watch["judged"] is True
    assert watch["rolled_back"] is True
    assert watch["backups"] == backups
    assert "state を書けない" in watch["error"]
    assert result["outcome"] == "failed"
    assert "旧モデルに戻した" in result["reason"]
    data = _read_json(_result_files(env)[0])
    assert data["watch"]["rolled_back"] is True
    assert "state を書けない" in data["watch"]["error"]
    # 状態は書けなかったので見張りは残る（次の夜にもう一度判定する）
    assert st.load_state().watch is not None
    env["rollback"].assert_called_once()
    env["result"].assert_called_once()
    env["train"].assert_not_called()

    # env は通知を差し替えているので、本物の通知の関数で中身を確かめる
    _, fields = _sent(MagicMock(return_value=True), _real_send_result, result)
    restored = [f for f in fields if "旧モデルに戻した" in f["name"]]
    assert restored and os.path.basename(backups[0]) in restored[0]["value"]
    spec, fields = _sent(MagicMock(return_value=True), _real_send_rollback, result)
    assert "戻した" in spec.title
    assert any("状態を保存できなかった" in f["name"] for f in fields)
    assert any(os.path.basename(backups[0]) in f["value"] for f in fields)


def test_watch_error_keeps_watch_and_fails(env):
    _swapped_env(env)
    env["accuracy"].side_effect = RuntimeError("DB が読めない")

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert "DB が読めない" in result["error"]
    assert st.load_state().watch is not None
    env["result"].assert_called_once()
    env["train"].assert_not_called()


def _day_rows(day: str, market: str, symbols: list[str]) -> list[dict]:
    """predicted_at が day（YYYYMMDD）の朝の、採点済みの行。"""
    return [
        {
            "market": market,
            "symbol": symbol,
            "predicted_at": f"{day}_073000",
            "predicted_ratio": 0.01 * (i + 1),
            "actual_ratio": 0.02 - 0.01 * i,
        }
        for i, symbol in enumerate(symbols)
    ]


_JP_FOUR = ["0000", "0001", "0002", "0003"]


def test_watch_keeps_waiting_when_a_day_has_no_jp_rows(env):
    _swapped_env(env)
    env["targets"].return_value = _targets(4)
    rows = []
    for day in ("20261002", "20261004", "20261005", "20261006"):
        rows += _day_rows(day, "jp", _JP_FOUR)
    rows += _day_rows("20261003", "us", ["AAPL", "MSFT", "NVDA", "AMZN"])
    env["accuracy"].return_value = pd.DataFrame(rows)

    result = job.run_backtest_promotion()

    watch = result["watch"]
    assert watch["judged"] is False
    assert watch["scored_days"] == 4
    assert watch["skipped_days"] == ["2026-10-03"]
    assert st.load_state().watch is not None
    env["rollback"].assert_not_called()


def test_watch_judges_on_five_days_without_the_skipped_day(env, monkeypatch):
    _swapped_env(env)
    env["targets"].return_value = _targets(4)
    spy = MagicMock(wraps=pw.baseline_metrics)
    monkeypatch.setattr(pw, "baseline_metrics", spy)
    rows = _day_rows("20261003", "us", ["AAPL", "MSFT"]) + _day_rows("20261003", "jp", ["0000"])
    for day in ("20261002", "20261004", "20261005", "20261006", "20261007"):
        rows += _day_rows(day, "jp", _JP_FOUR)
    env["accuracy"].return_value = pd.DataFrame(rows)

    result = job.run_backtest_promotion()

    watch = result["watch"]
    assert watch["judged"] is True
    assert watch["scored_days"] == 5
    assert watch["days"] == ["2026-10-02", "2026-10-04", "2026-10-05", "2026-10-06", "2026-10-07"]
    assert watch["skipped_days"] == ["2026-10-03"]
    measured = spy.call_args[0][0]
    assert len(measured) == 5 * len(_JP_FOUR)
    assert "2026-10-03" not in set(measured["_day"])
    assert st.load_state().watch is None


@pytest.mark.parametrize(
    "symbols,counted",
    [
        (["0000", "0001", "0002", "0003"], True),
        (["0000", "0001", "0002"], False),
        (["0000", "0001", "0002", "0002"], False),
    ],
    ids=["線ちょうど", "線の下", "同じ銘柄の2行は1銘柄"],
)
def test_watch_day_counts_only_at_the_jp_symbol_line(env, symbols, counted):
    # 全 5 銘柄の 8 割で、線は 4 銘柄
    _swapped_env(env)
    env["targets"].return_value = _targets(5)
    env["accuracy"].return_value = pd.DataFrame(_day_rows("20261002", "jp", symbols))

    watch = job.run_backtest_promotion()["watch"]

    assert watch["scored_days"] == (1 if counted else 0)
    assert watch["skipped_days"] == ([] if counted else ["2026-10-02"])
    assert watch["judged"] is False


def test_watch_day_does_not_count_us_rows_or_us_symbols_toward_the_jp_line(env):
    _swapped_env(env)
    env["targets"].return_value = _targets(5, n_us=500)
    rows = _day_rows("20261002", "jp", ["0000", "0001", "0002"])
    rows += _day_rows("20261002", "us", ["0003", "0004", "AAPL"])
    env["accuracy"].return_value = pd.DataFrame(rows)

    watch = job.run_backtest_promotion()["watch"]

    assert watch["scored_days"] == 0
    assert watch["skipped_days"] == ["2026-10-02"]


def _skipped_day_rows(n_skipped: int, n_counted: int = 0) -> pd.DataFrame:
    """jp が1銘柄だけの日（線 4 銘柄の 8 割の下）を n_skipped 日、4 銘柄の日を n_counted 日。"""
    rows = []
    for i in range(n_skipped + n_counted):
        day = (pd.Timestamp("2026-10-02") + pd.Timedelta(days=i)).strftime("%Y%m%d")
        rows += _day_rows(day, "jp", ["0000"] if i < n_skipped else _JP_FOUR)
    return pd.DataFrame(rows)


def test_watch_notifies_once_when_skipped_days_reach_the_line(env):
    _swapped_env(env)
    env["targets"].return_value = _targets(4)
    env["accuracy"].return_value = _skipped_day_rows(5, n_counted=2)

    result = job.run_backtest_promotion()

    watch = result["watch"]
    assert watch["judged"] is False
    assert watch["scored_days"] == 2
    assert len(watch["skipped_days"]) == 5
    assert watch["skipped_days_notified"] is True
    env["waiting"].assert_called_once()
    assert env["waiting"].call_args[0][0]["watch"]["skipped_days"] == watch["skipped_days"]
    state_watch = st.load_state().watch
    assert state_watch is not None
    assert state_watch["skipped_days_notified"] is True
    env["rollback"].assert_not_called()
    assert result["outcome"] == "skipped"


def test_watch_does_not_repeat_the_skipped_days_notice_on_the_next_night(env):
    _swapped_env(env)
    env["targets"].return_value = _targets(4)
    env["accuracy"].return_value = _skipped_day_rows(5)
    job.run_backtest_promotion()

    env["accuracy"].return_value = _skipped_day_rows(6)
    result = job.run_backtest_promotion()

    env["waiting"].assert_called_once()
    assert len(result["watch"]["skipped_days"]) == 6
    assert st.load_state().watch is not None


def test_watch_does_not_notify_below_the_skipped_days_line(env):
    _swapped_env(env)
    env["targets"].return_value = _targets(4)
    env["accuracy"].return_value = _skipped_day_rows(4, n_counted=4)

    result = job.run_backtest_promotion()

    env["waiting"].assert_not_called()
    assert "skipped_days_notified" not in result["watch"]
    assert "skipped_days_notified" not in st.load_state().watch


@pytest.mark.parametrize(
    "send",
    [MagicMock(side_effect=RuntimeError("Discord に届かない")), MagicMock(return_value=False)],
    ids=["例外", "False"],
)
def test_watch_stays_and_judgement_is_unchanged_when_the_notice_fails(env, send):
    backups = _swapped_env(env)
    env["targets"].return_value = _targets(4)
    env["accuracy"].return_value = _skipped_day_rows(5, n_counted=4)
    env["waiting"].side_effect = send.side_effect
    env["waiting"].return_value = send.return_value

    result = job.run_backtest_promotion()

    env["waiting"].assert_called_once()
    assert result["outcome"] == "skipped"
    assert result["watch"]["judged"] is False
    assert result["watch"]["scored_days"] == 4
    state_watch = st.load_state().watch
    assert state_watch["backups"] == backups
    # 送れなかった回は印を付けず、次の夜にもう一度知らせる
    assert "skipped_days_notified" not in state_watch
    env["rollback"].assert_not_called()


def test_watch_still_judges_after_the_skipped_days_notice(env):
    _swapped_env(env)
    env["targets"].return_value = _targets(4)
    env["accuracy"].return_value = _skipped_day_rows(5, n_counted=4)
    job.run_backtest_promotion()

    env["accuracy"].return_value = _skipped_day_rows(5, n_counted=5)
    result = job.run_backtest_promotion()

    assert result["watch"]["judged"] is True
    assert st.load_state().watch is None
    env["waiting"].assert_called_once()


def test_stale_features_notice_shows_nights_and_versions():
    from src.reporting.discord.notifications_backtest_watch import (
        send_backtest_promotion_stale_features,
    )

    result = {
        "stale_features_nights": 3,
        "features_version": "featold00000",
        "features_code_version": "featnew00000",
        "version": _VERSION,
        "features_scope": ["src/market_data", "config/settings.py"],
    }
    target = "src.reporting.discord.notifications_backtest_watch.send_status_fields"
    with patch(target, MagicMock(return_value=True)) as send:
        assert send_backtest_promotion_stale_features(result) is True
    spec, fields = send.call_args[0][:2]
    assert "特徴量の待ち" in spec.title
    values = {f["name"]: f["value"] for f in fields}
    assert values["🌙 続けて飛んだ夜"] == "3 晩"
    assert "featold00000" in values["🔖 特徴量の印"]
    assert "featnew00000" in values["🧩 今の特徴量の版"]
    assert "src/market_data" in values["📂 特徴量の版の範囲"]
    # (b) の原因だけを故障として案内する（#2086）
    assert "日次の道が走ったのに" in send.call_args.kwargs["description"]


def test_watch_waiting_notice_shows_skipped_and_counted_days():
    from src.reporting.discord.notifications_backtest_watch import (
        send_backtest_promotion_watch_waiting,
    )

    result = {
        "watch": {
            "version": "oldver000000",
            "scored_days": 2,
            "need_days": 5,
            "skipped_days": ["2026-10-02", "2026-10-03", "2026-10-04", "2026-10-05", "2026-10-06"],
            "need_symbols": 3.2,
            "n_universe_symbols": 4,
        }
    }
    target = "src.reporting.discord.notifications_backtest_watch.send_status_fields"
    with patch(target, MagicMock(return_value=True)) as send:
        assert send_backtest_promotion_watch_waiting(result) is True
    spec, fields = send.call_args[0][:2]
    assert "待っている" in spec.title
    values = {f["name"]: f["value"] for f in fields}
    assert values["✅ 数えた日"].startswith("2 日")
    assert values["⏭️ 飛ばした日"] == "5 日"
    assert "2026-10-06" in values["📅 飛ばした日の一覧"]


def test_watch_is_not_judged_without_jp_symbols_in_the_watchlist(env):
    backups = _swapped_env(env)
    env["targets"].return_value = _targets(0)
    env["accuracy"].return_value = _scored_rows(
        5, [0.01, 0.02, 0.03, 0.04], [0.02, 0.01, -0.01, -0.02]
    )

    result = job.run_backtest_promotion()

    assert result["watch"]["judged"] is False
    assert result["watch"]["scored_days"] == 0
    assert "jp" in result["watch"]["note"]
    assert st.load_state().watch["backups"] == backups
    env["rollback"].assert_not_called()


def test_watch_stays_when_the_watchlist_cannot_be_read(env):
    _swapped_env(env)
    env["targets"].side_effect = OSError("watchlist が読めない")
    env["accuracy"].return_value = _scored_rows(
        5, [0.01, 0.02, 0.03, 0.04], [0.02, 0.01, -0.01, -0.02]
    )

    result = job.run_backtest_promotion()

    assert result["outcome"] == "failed"
    assert "watchlist が読めない" in result["error"]
    assert result["watch"]["judged"] is False
    assert st.load_state().watch is not None
    env["rollback"].assert_not_called()
    env["result"].assert_called_once()


def test_dry_run_does_not_judge_watch(env):
    _swapped_env(env)
    env["accuracy"].return_value = _scored_rows(6, [0.01, 0.02], [0.02, -0.02])

    result = job.run_backtest_promotion(dry_run=True)

    assert result["outcome"] == "skipped"
    assert st.load_state().watch is not None
    env["accuracy"].assert_not_called()


# ---------------------------------------------------------------------------
# 週次の学習との排他
# ---------------------------------------------------------------------------

_WINS = {
    "challenger_wins": True,
    "production_hit_rate": 0.5,
    "production_sharpe": 0.5,
    "challenger_hit_rate": 0.6,
    "challenger_sharpe": 0.8,
}


def _weekly_patches(stack: ExitStack, mock_train, promote_result, mock_send):
    gate = MagicMock(eligible=True, reason="ok", criteria={})
    stack.enter_context(patch("config.settings.AUTO_PROMOTE_MODEL", True))
    stack.enter_context(
        patch("src.prediction.promotion_gate.evaluate_promotion", MagicMock(return_value=gate))
    )
    stack.enter_context(patch("src.prediction.promotion_gate.save_promotion_result"))
    stack.enter_context(
        patch(
            "src.prediction.shadow_evaluation.evaluate_shadow_models",
            MagicMock(return_value=_WINS),
        )
    )
    stack.enter_context(
        patch(
            "src.prediction.shadow_evaluation.promote_unified_challenger",
            MagicMock(return_value=promote_result),
        )
    )
    stack.enter_context(
        patch("src.orchestration.jobs.weekly_training._challengers_trained_this_week", lambda n: [])
    )
    stack.enter_context(patch("src.prediction.shadow_record.save_weekly_shadow_record"))
    stack.enter_context(
        patch("src.prediction.unified_model_pipeline.train_unified_model", mock_train)
    )
    stack.enter_context(patch("src.prediction.prediction_pipeline.run_accuracy_check"))
    stack.enter_context(patch("src.reporting.discord.discord_utils.send_drift_alert"))
    stack.enter_context(
        patch("src.reporting.discord.discord_utils.send_weekly_training_completion")
    )
    stack.enter_context(patch("src.reporting.discord.discord_utils.send_promotion_result"))
    stack.enter_context(patch("src.reporting.discord.discord_utils.send_webhook_text", mock_send))


def test_weekly_training_holds_unified_model_lock(env):
    from src.orchestration.jobs.weekly import run_weekly_training

    seen = []
    mock_train = MagicMock(side_effect=lambda **kw: seen.append(st.unified_model_lock().is_locked))
    with ExitStack() as stack:
        _weekly_patches(stack, mock_train, {"promoted": [], "skipped": []}, MagicMock())
        run_weekly_training()

    assert seen == [True, True]
    assert st.unified_model_lock().is_locked is False


def test_weekly_training_lock_timeout_notifies_and_does_not_train(env, monkeypatch):
    from src.orchestration.jobs.weekly import run_weekly_training

    lock = MagicMock()
    lock.acquire.side_effect = Timeout("lock")
    monkeypatch.setattr(
        "src.prediction.backtest_promotion.state.unified_model_lock", lambda *a, **k: lock
    )
    mock_train = MagicMock()
    mock_send = MagicMock()
    with ExitStack() as stack:
        _weekly_patches(stack, mock_train, {"promoted": [], "skipped": []}, mock_send)
        with pytest.raises(NonRetryableJobError, match="ロック"):
            run_weekly_training()

    mock_train.assert_not_called()
    assert mock_send.call_count == 1
    assert "ロック" in mock_send.call_args[0][0]


def test_weekly_promotion_clears_watch(env):
    from src.orchestration.jobs.weekly import run_weekly_training

    st.save_state(BacktestPromotionState(last_evaluated_version=_VERSION, watch=_watch([])))
    with ExitStack() as stack:
        _weekly_patches(stack, MagicMock(), {"promoted": ["x"], "skipped": []}, MagicMock())
        run_weekly_training()

    state = st.load_state()
    assert state.watch is None
    assert state.last_evaluated_version == _VERSION


def test_weekly_without_promotion_keeps_watch(env):
    from src.orchestration.jobs.weekly import run_weekly_training

    st.save_state(BacktestPromotionState(watch=_watch([])))
    with ExitStack() as stack:
        _weekly_patches(stack, MagicMock(), {"promoted": [], "skipped": ["x"]}, MagicMock())
        run_weekly_training()

    assert st.load_state().watch is not None


def test_weekly_promotion_clear_watch_failure_notifies_once_and_keeps_going(env):
    """昇格後の見張りの解除が落ちても、昇格ゲートの失敗にせず学び直しへ進む（#2587）。"""
    from src.orchestration.jobs.weekly import run_weekly_training

    mock_train = MagicMock()
    mock_send = MagicMock()
    mock_save = MagicMock()
    with ExitStack() as stack:
        _weekly_patches(stack, mock_train, {"promoted": ["x"], "skipped": []}, mock_send)
        stack.enter_context(
            patch("src.prediction.shadow_record.save_weekly_shadow_record", mock_save)
        )
        stack.enter_context(
            patch(
                "src.prediction.backtest_promotion.state.clear_watch",
                MagicMock(side_effect=OSError("state file not writable")),
            )
        )
        run_weekly_training()

    texts = [c.args[0] for c in mock_send.call_args_list]
    assert sum("仮の入れ替えの見張りの解除" in t for t in texts) == 1
    assert not any("昇格ゲート評価" in t for t in texts)
    assert mock_train.call_count == 2
    mock_save.assert_called_once()
    record = mock_save.call_args[0][0]
    assert record["promoted"] is True
    assert record["gate_failed"] is False


# ---------------------------------------------------------------------------
# スケジュール・入口
# ---------------------------------------------------------------------------


def test_schedule_config_has_nightly_backtest_promotion():
    from run_scheduler import SCHEDULE_CONFIG

    c = SCHEDULE_CONFIG["nightly_backtest_promotion"]
    assert (c["day_of_week"], c["hour"], c["minute"]) == ("mon-sun", 22, 0)
    assert c["trigger"] == "cron"
    assert c["period"] == "daily"
    assert c["recovery_delay_minutes"] == 60
    assert c["max_executions_per_period"] == 1
    assert (
        c["description"]
        == "毎日 22:00 - 予想のコードが変わったらバックテストで候補を評価し暫定昇格"
    )


def test_schedule_job_calls_run_backtest_promotion():
    import run_scheduler

    result = {"outcome": "lost", "lock_timeout": False}
    with patch("src.orchestration.scheduler.run_backtest_promotion", return_value=result) as run:
        run_scheduler.SCHEDULE_CONFIG["nightly_backtest_promotion"]["func"]()
    run.assert_called_once_with()


def _queue_manager(job_id: str, tmp_path, notifier=None) -> SchedulerQueueManager:
    """本番の SCHEDULE_CONFIG の job_id の設定のままのキューを作る。"""
    from run_scheduler import SCHEDULE_CONFIG

    return SchedulerQueueManager(
        {job_id: SCHEDULE_CONFIG[job_id]},
        state_file_path=str(tmp_path / "queue_state.json"),
        error_notifier=notifier,
    )


def _saved_statuses(tmp_path) -> list:
    saved = json.loads((tmp_path / "queue_state.json").read_text(encoding="utf-8"))
    return [e["status"] for e in saved["events"]]


@pytest.mark.parametrize(
    "result",
    [
        {"outcome": "failed", "lock_timeout": False, "reason": "見張りの判定に失敗"},
        {"outcome": "skipped", "lock_timeout": True, "reason": "統合モデルのロックが取れない"},
    ],
)
@patch("src.orchestration.scheduler_queue.time.sleep")
def test_nightly_job_failure_is_recorded_as_error_once(mock_sleep, result, tmp_path):
    """failed とロック切れは error で記録し、heartbeat を失敗にして、呼び直さない（#1564）"""
    notifier = MagicMock()
    manager = _queue_manager("nightly_backtest_promotion", tmp_path, notifier)

    with (
        patch("src.orchestration.scheduler.run_backtest_promotion", return_value=result) as run,
        patch("src.orchestration.scheduler_queue.ping_heartbeat") as ping,
        pytest.raises(NonRetryableJobError, match=result["reason"]),
    ):
        manager.run_job("nightly_backtest_promotion", reason="scheduled", force=True)

    run.assert_called_once_with()
    mock_sleep.assert_not_called()
    ping.assert_called_once_with("nightly_backtest_promotion", success=False)
    notifier.assert_called_once()
    statuses = _saved_statuses(tmp_path)
    assert "retry" not in statuses
    assert statuses[-1] == "error"


@pytest.mark.parametrize(
    "outcome,reason",
    [
        ("won", None),
        ("lost", "MAE が production より小さくない"),
        ("not_comparable", "道の一致の検査に落ちた"),
        ("skipped", "この版はもう比べた"),
    ],
)
def test_nightly_job_without_failure_is_recorded_as_success(outcome, reason, tmp_path):
    result = {"outcome": outcome, "lock_timeout": False, "reason": reason}
    notifier = MagicMock()
    manager = _queue_manager("nightly_backtest_promotion", tmp_path, notifier)

    with (
        patch("src.orchestration.scheduler.run_backtest_promotion", return_value=result),
        patch("src.orchestration.scheduler_queue.ping_heartbeat") as ping,
    ):
        manager.run_job("nightly_backtest_promotion", reason="scheduled", force=True)

    ping.assert_called_once_with("nightly_backtest_promotion", success=True)
    notifier.assert_not_called()
    assert _saved_statuses(tmp_path)[-1] == "success"


def test_nightly_job_records_error_after_writing_result_and_notifying(env, tmp_path):
    """本物の夜間ジョブで評価が落ちても、JSON と知らせを出してから error にし、学習し直さない"""
    env["evaluate"].side_effect = RuntimeError("評価が落ちた")
    manager = _queue_manager("nightly_backtest_promotion", tmp_path)

    with (
        patch("src.orchestration.scheduler_queue.ping_heartbeat"),
        pytest.raises(NonRetryableJobError, match="評価が落ちた"),
    ):
        manager.run_job("nightly_backtest_promotion", reason="scheduled", force=True)

    assert env["train"].call_count == 2
    env["result"].assert_called_once()
    assert len(_result_files(env)) == 1
    assert _saved_statuses(tmp_path)[-1] == "error"


@patch("src.orchestration.scheduler_queue.time.sleep")
def test_weekly_training_lock_timeout_is_error_and_recovers_same_day(
    mock_sleep, env, monkeypatch, tmp_path
):
    """週次学習のロック切れは error で記録し、呼び直さず、同じ日の補完に乗る（#1564）"""
    lock = MagicMock()
    lock.acquire.side_effect = Timeout("lock")
    monkeypatch.setattr(
        "src.prediction.backtest_promotion.state.unified_model_lock", lambda *a, **k: lock
    )
    job_id = "weekly_model_training"
    notifier = MagicMock()
    manager = _queue_manager(job_id, tmp_path, notifier)
    # 2026-11-03 は定時の曜日の火曜。定時は 11:00（#2845）、補完の待ちは 15 分
    now = datetime(2026, 11, 3, 11, 20, tzinfo=manager.tz)
    period_key = manager._build_period_key(manager.schedule_config[job_id], now)

    mock_train = MagicMock()
    with (
        ExitStack() as stack,
        patch("src.orchestration.scheduler_queue.ping_heartbeat") as ping,
    ):
        _weekly_patches(stack, mock_train, {"promoted": [], "skipped": []}, MagicMock())
        with pytest.raises(NonRetryableJobError):
            manager.run_job(job_id, reason="scheduled", period_key=period_key)

    lock.acquire.assert_called_once()
    mock_train.assert_not_called()
    mock_sleep.assert_not_called()
    ping.assert_called_once_with(job_id, success=False)
    notifier.assert_called_once()
    statuses = _saved_statuses(tmp_path)
    assert "retry" not in statuses
    assert statuses[-1] == "error"
    # 間（recovery_min_gap_minutes）の中でも、ロック切れの回の補完は待たない（#1682）
    assert manager.should_recover(job_id, now=now) is True


def test_cli_passes_flags_and_prints_result_path(capsys):
    import run_backtest_promotion as cli

    fake = MagicMock(return_value={"outcome": "won", "result_path": "/x/20261103_220000.json"})
    with (
        patch("src.orchestration.jobs.backtest_promotion_job.run_backtest_promotion", fake),
        patch("src.orchestration.port_wiring.wire_ports"),
    ):
        cli.main(["--force", "--dry-run"])

    fake.assert_called_once_with(force=True, dry_run=True)
    assert "/x/20261103_220000.json" in capsys.readouterr().out


def test_cli_without_result_file_prints_reason(capsys):
    import run_backtest_promotion as cli

    fake = MagicMock(
        return_value={"outcome": "skipped", "reason": "同じ版はもう比べた", "result_path": None}
    )
    with (
        patch("src.orchestration.jobs.backtest_promotion_job.run_backtest_promotion", fake),
        patch("src.orchestration.port_wiring.wire_ports"),
    ):
        cli.main([])

    fake.assert_called_once_with(force=False, dry_run=False)
    assert "同じ版はもう比べた" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 通知
# ---------------------------------------------------------------------------


def _sent(send, func, result) -> tuple:
    with patch("src.reporting.discord.notifications_model.send_status_fields", send):
        assert func(result) is True
    spec, fields = send.call_args[0][:2]
    return spec, fields


@pytest.mark.parametrize(
    "outcome,word",
    [
        ("won", "勝ち"),
        ("lost", "負け"),
        ("not_comparable", "比べが成り立たない"),
        ("failed", "失敗"),
    ],
)
def test_result_notification_title_follows_outcome(outcome, word):
    from src.reporting.discord import notifications_model as nm

    result = {
        "outcome": outcome,
        "version": _VERSION,
        "cutoff": "2026-10-06",
        "dates": ["2026-10-06", "2026-11-02"],
        "evaluation": {
            "n_symbols": 20,
            "candidate": _CANDIDATE,
            "production": _PRODUCTION,
            "daily": [{"diff": 0.01}, {"diff": -0.01}, {"diff": None}],
            "path_check": {"compared": 50, "max_abs_diff": 0.0, "passed": True},
            "decision": {"won": outcome == "won", "reasons": ["MAE が小さくない"]},
        },
        "error": "RuntimeError: 空" if outcome == "failed" else None,
        "result_path": "/r/20261103_220000.json",
        "dry_run": False,
    }
    spec, fields = _sent(MagicMock(return_value=True), nm.send_backtest_promotion_result, result)
    assert word in spec.title
    text = "\n".join(f["value"] for f in fields)
    assert _VERSION in text
    assert "20 銘柄" in text
    assert "1/3 日" in text
    if outcome != "failed":
        assert "MAE が小さくない" in text
    assert all(len(f["value"]) <= 1024 for f in fields)


def test_result_notification_shows_path_check_by_market_and_skip_reason():
    from src.reporting.discord import notifications_model as nm

    result = {
        "outcome": "failed",
        "version": _VERSION,
        "evaluation": {
            "path_check": {
                "compared": 25,
                "max_abs_diff": 0.0,
                "passed": False,
                "compared_by_market": {"jp": 0, "us": 25},
                "skipped_by_reason": {
                    "no_base_price": 1,
                    "stale_features": 2,
                    "live_none": 0,
                    "production_none": 3,
                },
            },
        },
    }
    _, fields = _sent(MagicMock(return_value=True), nm.send_backtest_promotion_result, result)
    value = next(f["value"] for f in fields if "道の一致" in f["name"])
    assert "NG" in value
    assert "jp 0 / us 25" in value
    assert "基準の値段が無い 1" in value
    assert "特徴量が古い 2" in value
    assert "この道の予想が無い 3" in value
    assert "本番の予想が無い" not in value


def test_result_notification_for_skip_has_reason():
    from src.reporting.discord import notifications_model as nm

    result = {"outcome": "skipped", "reason": "ロックが取れない", "result_path": None}
    spec, fields = _sent(MagicMock(return_value=True), nm.send_backtest_promotion_result, result)
    assert "見送り" in spec.title
    assert any("ロックが取れない" in f["value"] for f in fields)


def test_swap_notification_lists_backups():
    from src.reporting.discord import notifications_model as nm

    result = {"version": _VERSION, "backups": ["/m/UnifiedStockXGBoost_20261103_220000.joblib"]}
    spec, fields = _sent(MagicMock(return_value=True), nm.send_backtest_promotion_swap, result)
    assert "入れ替え" in spec.title
    assert any("UnifiedStockXGBoost_20261103_220000" in f["value"] for f in fields)


@pytest.mark.parametrize("rolled_back,word", [(True, "戻した"), (False, "戻さない")])
def test_rollback_notification_title_follows_verdict(rolled_back, word):
    from src.reporting.discord import notifications_model as nm

    result = {
        "watch": {
            "version": _VERSION,
            "scored_days": 5,
            "live": {"hit_rate_minus_majority": -0.01, "rank_corr": -0.2, "predicted_up_rate": 1},
            "triggered": ["実測の順位相関が0以下（-0.2）"],
            "old_is_better": rolled_back,
            "rolled_back": rolled_back,
        },
        "result_path": "/r/x.json",
    }
    spec, fields = _sent(MagicMock(return_value=True), nm.send_backtest_promotion_rollback, result)
    assert word in spec.title
    assert any("順位相関" in f["value"] for f in fields)
