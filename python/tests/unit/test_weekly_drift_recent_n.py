"""週次学習の後のドリフト警告を、日次の検査と同じ直近の件数で数えるテスト（#3872）。

日次のドリフト検査は銘柄ごとの直近 DRIFT_RECENT_N 件の採点で学び直しを決める。週次学習の後の
警告も同じ件数の表で判定し、学び直し済みの銘柄の古い外れで日次と食い違わないようにする。
日次の [2/6] の精度の知らせが使う run_accuracy_check の既定の戻りの件数は変えない。
"""

from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
from tests.unit.models_dir_isolation import isolate_models_dir  # noqa: F401

from src.domain.types import SymbolTask
from src.reporting.drift_thresholds import DRIFT_RECENT_N, DriftThresholds

_THRESHOLDS = DriftThresholds()
_BOUNDARY = "src.prediction.challenger_window.current_production_changed_at"
_CHALLENGERS = ["UnifiedStockXGBoost_challenger", "UnifiedStockLightGBM_challenger"]
_PRODUCTIONS = ["UnifiedStockXGBoost", "UnifiedStockLightGBM"]
_GOOD = (True, 0.005)
_BAD = (False, 0.100)


def _stamp(days_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y%m%d_%H%M%S")


def _scores() -> dict[str, list[tuple[bool, float]]]:
    """銘柄ごとの採点（新しい順）。RECOVERED は直近20件が良く、21〜30件目が悪い。"""
    scores = {f"OK{i}": [_GOOD] * 30 for i in range(10)}
    scores["RECOVERED"] = [_GOOD] * 20 + [_BAD] * 10
    scores["DRIFTED"] = [_BAD] * 20 + [_GOOD] * 10
    return scores


def _fake_load_drift_summary(horizon: int = 1, recent_n: int = 30, **_kwargs) -> pd.DataFrame:
    """load_drift_summary と同じく、銘柄ごとに新しい方から recent_n 件で集計する。"""
    rows = []
    for symbol, scored in _scores().items():
        window = scored[:recent_n]
        rows.append(
            {
                "market": "jp",
                "symbol": symbol,
                "direction_accuracy": sum(m for m, _ in window) / len(window),
                "mean_abs_error": sum(e for _, e in window) / len(window),
                "n_samples": len(window),
                "last_predicted_at": _stamp(1),
            }
        )
    return pd.DataFrame(rows)


def test_drift_recent_n_is_20():
    """日次の検査と週次の警告が使う件数は20件（Hit Rate の幅を決めた件数と同じ）。"""
    from src.reporting.drift_thresholds import DRIFT_HIT_RATE_MARGIN_REFERENCE_SAMPLES

    assert DRIFT_RECENT_N == 20
    assert DRIFT_RECENT_N == DRIFT_HIT_RATE_MARGIN_REFERENCE_SAMPLES


def _run_accuracy_check(**kwargs) -> MagicMock:
    from src.prediction.prediction_pipeline import run_accuracy_check

    df_pred = pd.DataFrame([{"market": "jp", "symbol": None, "predicted_at": "20261201_220000"}])
    mock_summary = MagicMock(return_value=pd.DataFrame())
    with patch("src.prediction.db.load_prediction_results", return_value=df_pred), patch(
        "src.prediction.db.save_prediction_accuracy"
    ), patch("src.prediction.db.load_drift_summary", mock_summary), patch(
        _BOUNDARY, return_value=None
    ), patch(
        "src.prediction.accuracy_skip_record.write_accuracy_skip_record"
    ):
        run_accuracy_check(horizon=1, model_name="production", **kwargs)
    return mock_summary


def test_run_accuracy_check_passes_drift_recent_n():
    """件数を渡すと、戻りの表をその件数で読む。"""
    mock_summary = _run_accuracy_check(drift_recent_n=DRIFT_RECENT_N)

    assert mock_summary.call_args.kwargs["recent_n"] == DRIFT_RECENT_N


def test_run_accuracy_check_default_keeps_default_window():
    """件数を渡さない呼び方（日次の [2/6]）は、今までどおり既定の件数で読む。"""
    mock_summary = _run_accuracy_check()

    assert "recent_n" not in mock_summary.call_args.kwargs


def _enter_weekly_patches(stack: ExitStack, tmp_path, accuracy: MagicMock, alert: MagicMock):
    # 影の比べ・昇格ゲートの止め方は test_weekly_training_stage_notify_unit と同じ
    (tmp_path / "unified").mkdir(exist_ok=True)
    stack.enter_context(patch("config.settings.AUTO_PROMOTE_MODEL", False))
    stack.enter_context(patch("src.prediction.promotion_gate.evaluate_promotion"))
    stack.enter_context(patch("src.prediction.promotion_gate.save_promotion_result"))
    stack.enter_context(
        patch(
            "src.prediction.shadow_evaluation.evaluate_shadow_models",
            return_value={
                "challenger_wins": False,
                "production_hit_rate": 0.5,
                "production_sharpe": 0.5,
                "challenger_hit_rate": 0.5,
                "challenger_sharpe": 0.5,
            },
        )
    )
    stack.enter_context(patch("src.prediction.shadow_evaluation.promote_unified_challenger"))
    stack.enter_context(
        patch("src.prediction.shadow_evaluation._UNIFIED_PRODUCTION_NAMES", _PRODUCTIONS)
    )
    stack.enter_context(
        patch("src.prediction.shadow_evaluation._UNIFIED_CHALLENGER_NAMES", _CHALLENGERS)
    )
    stack.enter_context(patch("src.prediction.unified_model_pipeline.train_unified_model"))
    stack.enter_context(
        patch("src.utils.data_path_utils.get_models_dir", return_value=str(tmp_path))
    )
    stack.enter_context(patch("src.prediction.prediction_pipeline.run_accuracy_check", accuracy))
    stack.enter_context(
        patch("src.orchestration.jobs.weekly_drift_alert.send_weekly_drift_alert", alert)
    )
    stack.enter_context(
        patch("src.reporting.discord.discord_utils.send_weekly_training_completion")
    )
    stack.enter_context(patch("src.reporting.discord.discord_utils.send_promotion_result"))
    stack.enter_context(patch("src.reporting.discord.discord_utils.send_webhook_text"))


def test_weekly_training_reads_summary_with_daily_window(tmp_path):
    """週次学習の後の警告に渡る表は、日次の検査と同じ件数で読む。"""
    from src.orchestration.jobs.weekly import run_weekly_training

    accuracy = MagicMock(return_value=pd.DataFrame())
    alert = MagicMock(return_value=False)
    with ExitStack() as stack:
        _enter_weekly_patches(stack, tmp_path, accuracy, alert)
        run_weekly_training()

    accuracy.assert_called_once()
    assert accuracy.call_args.kwargs["model_name"] == "production"
    assert accuracy.call_args.kwargs["drift_recent_n"] == DRIFT_RECENT_N
    alert.assert_called_once_with(accuracy.return_value, horizon=1)


def _daily_triggered() -> set[str]:
    from src.orchestration.jobs.drift_check import run_daily_drift_check

    tasks = [SymbolTask(market="jp", symbol=s) for s in _scores()]
    with ExitStack() as stack:
        stack.enter_context(
            patch("src.prediction.db.load_drift_summary", side_effect=_fake_load_drift_summary)
        )
        stack.enter_context(patch(_BOUNDARY, return_value=None))
        stack.enter_context(
            patch(
                "src.orchestration.jobs.drift_check.load_drift_thresholds",
                return_value=_THRESHOLDS,
            )
        )
        stack.enter_context(patch("src.orchestration.jobs.drift_check.record_drift_warn_streak"))
        stack.enter_context(patch("src.orchestration.jobs.drift_check.write_drift_check_record"))
        stack.enter_context(
            patch("src.orchestration.jobs.drift_check._is_recently_retrained", return_value=False)
        )
        notify = stack.enter_context(
            patch("src.reporting.discord.discord_utils.send_drift_retrain_notification")
        )
        stack.enter_context(
            patch("src.watchlist.batch_runner.load_target_symbols", return_value=tasks)
        )
        stack.enter_context(
            patch(
                "src.prediction.training_pipeline.train_models_for_symbol_task",
                return_value={"status": "failed"},
            )
        )
        run_daily_drift_check()
    return {s["symbol"] for s in notify.call_args.args[0]}


def _weekly_triggered() -> set[str]:
    from src.orchestration.jobs.weekly_drift_alert import send_weekly_drift_alert
    from src.prediction.prediction_pipeline import run_accuracy_check

    df_pred = pd.DataFrame([{"market": "jp", "symbol": None, "predicted_at": "20261201_220000"}])
    with ExitStack() as stack:
        stack.enter_context(
            patch("src.prediction.db.load_prediction_results", return_value=df_pred)
        )
        stack.enter_context(patch("src.prediction.db.save_prediction_accuracy"))
        stack.enter_context(
            patch("src.prediction.db.load_drift_summary", side_effect=_fake_load_drift_summary)
        )
        stack.enter_context(patch(_BOUNDARY, return_value=None))
        stack.enter_context(patch("src.prediction.accuracy_skip_record.write_accuracy_skip_record"))
        stack.enter_context(
            patch(
                "src.orchestration.jobs.weekly_drift_alert.load_drift_thresholds",
                return_value=_THRESHOLDS,
            )
        )
        send = stack.enter_context(
            patch("src.reporting.discord.discord_utils.send_drift_alert", return_value=True)
        )
        summary = run_accuracy_check(
            horizon=1,
            model_name="production",
            model_version_filter="production",
            drift_recent_n=DRIFT_RECENT_N,
        )
        send_weekly_drift_alert(summary, horizon=1)
    return set(send.call_args.args[0]["symbol"])


def test_daily_and_weekly_flag_same_symbols():
    """直近20件は良く21〜30件目が悪い銘柄を、日次も週次も超過としない。"""
    daily = _daily_triggered()
    weekly = _weekly_triggered()

    assert daily == {"DRIFTED"}
    assert weekly == daily
    # 30件の窓なら RECOVERED の古い外れが MAE の線（下限 0.02）を超える
    from src.reporting.drift_thresholds import select_drifted_symbols

    wide = select_drifted_symbols(_fake_load_drift_summary(recent_n=30), _THRESHOLDS)
    assert "RECOVERED" in set(wide.triggered["symbol"])
