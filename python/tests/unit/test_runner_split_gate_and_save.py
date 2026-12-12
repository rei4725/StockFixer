"""runner から移したゲートの値の写しと発注のまとめの保存（#2859）。"""

import logging
from unittest.mock import MagicMock

import pandas as pd
import pytest

from config.settings import MIN_CHANGE_RATIO
from src.domain.types import OrderRunSummary
from src.trading.execution.gate_record import note_gate_values
from src.trading.execution.recording import save_order_run_summary
from src.trading.execution.stats import _new_stats
from src.trading.types import CorrelationGateResult, TradingGateStatus


def _predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["7203", "6758", "9984"],
            "multi_horizon_score": [0.01, float("nan"), 0.02],
            "threshold_scale": [1.25, 1.25, 1.25],
        }
    )


def test_note_gate_values_copies_keys_and_values():
    stats = _new_stats()
    gate = TradingGateStatus(
        is_allowed=True, stop_active=False, daily_loss=-1.5, daily_loss_limit=2.0
    )
    corr = CorrelationGateResult(
        is_allowed=False,
        enc=1.8,
        enc_threshold=2.0,
        avg_correlation=0.6,
        n_symbols=3,
        symbols=["6758", "7203", "8306"],
    )
    note_gate_values(stats, gate, corr, _predictions(), {"7203", "6758", "8306"})
    assert stats["daily_loss"] == -1.5
    assert stats["daily_loss_limit"] == 2.0
    assert stats["n_held_symbols"] == 3
    assert stats["held_symbols_list"] == ["6758", "7203", "8306"]
    assert stats["held_without_prediction_symbols"] == ["6758", "8306"]
    assert stats["correlation_blocked"] is True
    assert stats["enc"] == 1.8
    assert stats["avg_correlation"] == 0.6
    assert stats["correlation_n_symbols"] == 3
    assert stats["correlation_symbols"] == ["6758", "7203", "8306"]
    assert stats["threshold_scale"] == 1.25
    assert isinstance(stats["threshold_scale"], float)


def test_note_gate_values_keeps_none_symbols_when_unevaluated():
    stats = _new_stats()
    gate = TradingGateStatus(is_allowed=True, stop_active=False)
    corr = CorrelationGateResult(
        is_allowed=True,
        enc=None,
        enc_threshold=2.0,
        avg_correlation=None,
        n_symbols=None,
        symbols=None,
    )
    note_gate_values(stats, gate, corr, _predictions(), set())
    assert stats["correlation_symbols"] is None
    assert stats["correlation_blocked"] is None  # 評価しなかった朝は None（#3100）
    assert stats["daily_loss"] is None
    assert stats["n_held_symbols"] == 0
    assert stats["held_symbols_list"] == []


def _filled_stats():
    stats = _new_stats()
    stats.update(
        {
            "buy_orders": 2,
            "sell_orders": 1,
            "short_orders": 3,
            "skipped": 4,
            "skipped_min_change": 5,
            "total_turnover": 123456.0,
        }
    )
    return stats


def test_save_order_run_summary_passes_values():
    sink = MagicMock()
    save_order_run_summary(sink, _filled_stats(), market="jp", mode="paper")
    sink.save.assert_called_once()
    summary = sink.save.call_args.args[0]
    assert isinstance(summary, OrderRunSummary)
    assert len(summary.run_id) == 12
    assert summary.market == "jp"
    assert summary.mode == "paper"
    assert summary.buy_orders == 2
    assert summary.sell_orders == 1
    assert summary.short_orders == 3
    assert summary.skipped == 4
    assert summary.skipped_min_change == 5
    assert summary.total_turnover == 123456.0
    assert summary.min_change_ratio == MIN_CHANGE_RATIO


def test_save_order_run_summary_logs_error_and_does_not_raise(caplog):
    sink = MagicMock()
    sink.save.side_effect = RuntimeError("db down")
    with caplog.at_level(logging.ERROR):
        save_order_run_summary(sink, _filled_stats(), market="jp", mode="paper")
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert [r.getMessage() for r in errors] == ["[exec] order_run_summary 保存失敗"]
    assert errors[0].exc_info is not None


@pytest.mark.parametrize("mode", ["paper"])
def test_save_order_run_summary_writes_mode(mode):
    sink = MagicMock()
    save_order_run_summary(sink, _filled_stats(), market="jp", mode=mode)
    assert sink.save.call_args.args[0].mode == mode
