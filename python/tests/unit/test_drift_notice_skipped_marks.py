"""ドリフトの再学習の知らせが、直近に学び直したため外す銘柄に印を付けることのテスト（#2434）。"""

import os
import time
from unittest.mock import patch

import pandas as pd

from src.domain.types import SymbolTask
from src.orchestration.jobs.drift_check import run_daily_drift_check
from src.reporting.discord import notifications_drift
from src.reporting.discord.notifications_drift import send_drift_retrain_notification

_MARK = "（直近に学び直したため外す）"

_SYMBOLS = [
    {"market": "jp", "symbol": "285A", "mean_abs_error": 0.16, "direction_accuracy": 0.4},
    {"market": "us", "symbol": "LITE", "mean_abs_error": 0.15, "direction_accuracy": 0.5},
    {"market": "jp", "symbol": "7203", "mean_abs_error": 0.05, "direction_accuracy": 0.45},
]

# 引数を足す前の送る文（skipped_keys を渡さないときは、これと1文字も変わらない）
_EXPECTED_WITHOUT_SKIPPED = "\n".join(
    [
        "**[ドリフト検知・自動再学習トリガー] 2026/12/02 18:00 JST**",
        "MAE閾値=2.00% / Hit Rate閾値=45%",
        "対象銘柄数: 3",
        "",
        "• `jp/285A` MAE=0.1600 HitRate=40.0%",
        "• `us/LITE` MAE=0.1500 HitRate=50.0%",
        "• `jp/7203` MAE=0.0500 HitRate=45.0%",
    ]
)


def _sent_text(**kwargs) -> str:
    with (
        patch.object(notifications_drift, "format_jst", return_value="2026/12/02 18:00 JST"),
        patch.object(notifications_drift, "symbol_name_suffix", return_value=""),
        patch.object(notifications_drift, "send_webhook_text", return_value=True) as send,
    ):
        assert send_drift_retrain_notification(list(_SYMBOLS), 0.02, 0.45, **kwargs) is True
    send.assert_called_once()
    return send.call_args.args[0]


def test_text_without_skipped_keys_is_unchanged():
    assert _sent_text() == _EXPECTED_WITHOUT_SKIPPED


def test_empty_skipped_keys_adds_count_line():
    """外す銘柄が無い日（空の集合）は、今の文に「学び直す数・外す数」の1行だけを足す。"""
    lines = _sent_text(skipped_keys=set()).splitlines()
    assert "学び直す数: 3 / 外す数: 0" in lines
    assert not any(_MARK in line for line in lines)


def test_skipped_symbols_are_marked_and_counted():
    lines = _sent_text(skipped_keys={("jp", "285A"), ("us", "LITE")}).splitlines()
    assert lines[:4] == [
        "**[ドリフト検知・自動再学習トリガー] 2026/12/02 18:00 JST**",
        "MAE閾値=2.00% / Hit Rate閾値=45%",
        "対象銘柄数: 3",
        "学び直す数: 1 / 外す数: 2",
    ]
    assert f"• `jp/285A` MAE=0.1600 HitRate=40.0% {_MARK}" in lines
    assert f"• `us/LITE` MAE=0.1500 HitRate=50.0% {_MARK}" in lines
    assert "• `jp/7203` MAE=0.0500 HitRate=45.0%" in lines


def test_skipped_key_needs_same_market():
    """市場が違えば同じ記号でも外さない（キーは市場と記号の組）。"""
    lines = _sent_text(skipped_keys={("us", "285A")}).splitlines()
    assert "学び直す数: 3 / 外す数: 0" in lines
    assert not any(_MARK in line for line in lines)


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
@patch("src.reporting.discord.discord_utils.send_drift_retrain_notification")
@patch("src.prediction.db.load_drift_summary")
def test_drift_check_passes_skipped_keys(
    mock_load_summary, mock_notify, mock_load_symbols, mock_train, _streak, _write, tmp_path
):
    """ジョブは外した銘柄の組を skipped_keys で渡し、知らせの一覧と学び直す銘柄は変えない。"""
    rows = [_row(f"S{i}", 0.058) for i in range(8)] + [_row("FRESH", 0.16), _row("OLD", 0.15)]
    mock_load_summary.return_value = pd.DataFrame(rows)
    mock_load_symbols.return_value = [SymbolTask(market="jp", symbol=r["symbol"]) for r in rows]
    mock_train.return_value = {"status": "success"}
    _write_models(tmp_path, "FRESH", days_ago=3)

    with patch("src.utils.data_path_utils.get_models_dir", return_value=str(tmp_path)):
        run_daily_drift_check()

    mock_notify.assert_called_once()
    assert mock_notify.call_args.kwargs["skipped_keys"] == {("jp", "FRESH")}
    notified = sorted(s["symbol"] for s in mock_notify.call_args.args[0])
    assert notified == ["FRESH", "OLD"]
    assert sorted(c.args[0].symbol for c in mock_train.call_args_list) == ["OLD"]
