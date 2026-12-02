"""ドリフトの再学習の知らせの「学び直す数」が、実際に学び直す数と一致することのテスト（#2454）。"""

import os
import time
from unittest.mock import patch

import pandas as pd

from src.domain.types import SymbolTask
from src.orchestration.jobs.drift_check import run_daily_drift_check
from src.reporting.discord import notifications_drift
from src.reporting.discord.notifications_drift import send_drift_retrain_notification

_SYMBOLS = [
    {"market": "jp", "symbol": "285A", "mean_abs_error": 0.16, "direction_accuracy": 0.4},
    {"market": "us", "symbol": "LITE", "mean_abs_error": 0.15, "direction_accuracy": 0.5},
]


def _sent_text(**kwargs) -> str:
    with (
        patch.object(notifications_drift, "format_jst", return_value="2026/12/03 18:00 JST"),
        patch.object(notifications_drift, "symbol_name_suffix", return_value=""),
        patch.object(notifications_drift, "send_webhook_text", return_value=True) as send,
    ):
        assert send_drift_retrain_notification(list(_SYMBOLS), 0.02, 0.45, **kwargs) is True
    send.assert_called_once()
    return send.call_args.args[0]


def test_retrain_count_replaces_in_list_count_and_adds_outside_line():
    lines = _sent_text(skipped_keys={("jp", "285A")}, retrain_count=2).splitlines()
    assert lines[3] == "学び直す数: 2 / 外す数: 1"
    assert lines[4] == "一覧の外から学び直す数: 1"
    assert lines[5] == ""


def test_retrain_count_equal_to_in_list_keeps_text():
    """一覧の外から学び直す銘柄が無ければ、retrain_count を渡さないときと同じ文。"""
    keys = {("jp", "285A")}
    assert _sent_text(skipped_keys=keys, retrain_count=1) == _sent_text(skipped_keys=keys)


def _row(symbol: str, mae: float) -> dict:
    return {
        "market": "jp",
        "symbol": symbol,
        "mean_abs_error": mae,
        "direction_accuracy": 0.55,
        "n_samples": 20,
    }


def _write_models(models_dir, symbol: str, days_ago: float) -> None:
    subdir = os.path.join(str(models_dir), f"jp_{symbol}")
    os.makedirs(subdir, exist_ok=True)
    mtime = time.time() - days_ago * 86400
    for name in ("StockXGBoostModel", "StockLightGBMModel"):
        path = os.path.join(subdir, f"{name}.joblib")
        with open(path, "wb") as f:
            f.write(b"x")
        os.utime(path, (mtime, mtime))


@patch("src.orchestration.jobs.drift_check.write_drift_check_record")
@patch("src.orchestration.jobs.drift_check.record_drift_warn_streak")
@patch("src.prediction.training_pipeline.train_models_for_symbol_task")
@patch("src.watchlist.batch_runner.load_target_symbols")
@patch("src.prediction.db.load_drift_summary")
@patch(
    "src.utils.db.system_config.get_config_value",
    side_effect=lambda key, default=None: "1" if key == "drift.max_retrain_per_run" else default,
)
def test_notice_count_matches_retrain_targets_over_cap(
    _cfg, mock_load_summary, mock_load_symbols, mock_train, _streak, mock_write, tmp_path
):
    """閾値超えが上限1件を超え、一覧の FRESH を外して一覧の外の OLD を学び直す日。"""
    rows = [_row(f"S{i}", 0.058) for i in range(8)] + [_row("FRESH", 0.16), _row("OLD", 0.15)]
    mock_load_summary.return_value = pd.DataFrame(rows)
    mock_load_symbols.return_value = [SymbolTask(market="jp", symbol=r["symbol"]) for r in rows]
    mock_train.return_value = {"status": "success"}
    _write_models(tmp_path, "FRESH", days_ago=3)

    with (
        patch("src.utils.data_path_utils.get_models_dir", return_value=str(tmp_path)),
        patch.object(notifications_drift, "format_jst", return_value="2026/12/03 18:00 JST"),
        patch.object(notifications_drift, "symbol_name_suffix", return_value=""),
        patch.object(notifications_drift, "send_webhook_text", return_value=True) as send,
    ):
        run_daily_drift_check()

    retrain_targets = mock_write.call_args.args[0].retrain_targets
    assert retrain_targets == 1
    assert [c.args[0].symbol for c in mock_train.call_args_list] == ["OLD"]
    lines = send.call_args.args[0].splitlines()
    assert f"学び直す数: {retrain_targets} / 外す数: 1" in lines
    assert "一覧の外から学び直す数: 1" in lines
