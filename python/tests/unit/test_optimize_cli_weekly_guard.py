"""手で流す最適化の CLI が、週の最適化と違う設定で本番の最適パラメータを書かない（#3323）。

コストと予想の入力（--model-type・--ensemble・--source・--n-splits・--initial-cash・
--fee-rate・--slippage・--no-dynamic-slippage）が週の最適化と違えば、単体の CLI は
CSV と表示だけを出して save_optimal_params_json を呼ばず、バッチの CLI は計算の前に
parser.error（終了コード 2）で断る。
"""

import inspect
import sys
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import run_backtest_optimize
import run_backtest_optimize_batch

from src.backtest.optimizer import batch as optimizer_batch
from src.domain.types import SymbolTask
from src.orchestration.jobs import weekly_optimization

_WEEKLY_KEYS = (
    "model_type",
    "ensemble",
    "source",
    "n_splits",
    "initial_cash",
    "fee_rate",
    "slippage",
    "dynamic_slippage",
)


def test_weekly_settings_match_weekly_job(monkeypatch):
    """写した値が、週の最適化（グリッド）が run_optimize_batch に渡す設定と一致する。"""
    monkeypatch.delenv("USE_OPTUNA", raising=False)
    batch = MagicMock(return_value=[])
    with (
        patch("src.watchlist.batch_runner.load_target_symbols", return_value=[]),
        patch("src.backtest.optimizer.run_optimize_batch", batch),
        patch("src.orchestration.jobs.optimize_run_record.start_optimize_run_record"),
        patch("src.orchestration.jobs.optimize_run_record.finish_optimize_run_record"),
        patch("src.orchestration.jobs.optimize_memory_trace.OptimizeMemoryTracer"),
        patch("src.reporting.discord.discord_utils.send_optimization_completion"),
        patch.object(weekly_optimization, "raise_if_optimization_mostly_failed"),
    ):
        weekly_optimization.run_weekly_optimization()

    batch.assert_called_once()
    defaults = {
        name: p.default
        for name, p in inspect.signature(optimizer_batch.run_optimize_batch).parameters.items()
        if p.default is not inspect.Parameter.empty
    }
    effective = {**defaults, **batch.call_args.kwargs}
    expected = {key: effective[key] for key in _WEEKLY_KEYS}
    assert run_backtest_optimize.WEEKLY_OPTIMIZATION_SETTINGS == expected


def _mismatch(**overrides):
    kwargs = dict(run_backtest_optimize.WEEKLY_OPTIMIZATION_SETTINGS)
    kwargs.update(overrides)
    return run_backtest_optimize.weekly_settings_mismatch(**kwargs)


def test_weekly_settings_pass():
    assert _mismatch() == []
    assert _mismatch(fee_rate=0.001) == []


@pytest.mark.parametrize(
    "overrides, flag",
    [
        (dict(fee_rate=0.0), "--fee-rate"),
        (dict(slippage=0.0), "--slippage"),
        (dict(dynamic_slippage=False), "--no-dynamic-slippage"),
        (dict(model_type="LightGBMModel"), "--model-type"),
        (dict(ensemble=True), "--ensemble"),
        (dict(source="api"), "--source"),
        (dict(n_splits=3), "--n-splits"),
        (dict(initial_cash=500_000.0), "--initial-cash"),
    ],
)
def test_weekly_settings_mismatch_hits(overrides, flag):
    assert _mismatch(**overrides) == [flag]


def test_batch_uses_same_judge():
    assert (
        run_backtest_optimize_batch.weekly_settings_mismatch
        is run_backtest_optimize.weekly_settings_mismatch
    )


def _run_single(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["prog", "--market", "jp", "--symbol", "7203", *argv])
    ok_df = pd.DataFrame([{"threshold": 0.0, "sharpe_ratio": 1.0}])
    logger = MagicMock()
    save_json = MagicMock(return_value="config/optimal_params.json")
    save_csv = MagicMock(return_value="r.csv")
    with (
        patch("src.orchestration.port_wiring.wire_ports"),
        patch.object(run_backtest_optimize, "run_optimization", return_value=ok_df),
        patch.object(run_backtest_optimize, "print_optimization_results") as printer,
        patch.object(run_backtest_optimize, "save_optimization_results", save_csv),
        patch.object(run_backtest_optimize, "save_optimal_params_json", save_json),
        patch.object(run_backtest_optimize, "logger", logger),
    ):
        run_backtest_optimize.main()
    return save_json, save_csv, printer, logger


@pytest.mark.parametrize(
    "argv, flag",
    [
        (["--fee-rate", "0"], "--fee-rate"),
        (["--slippage", "0"], "--slippage"),
        (["--no-dynamic-slippage"], "--no-dynamic-slippage"),
        (["--model-type", "LightGBMModel"], "--model-type"),
        (["--ensemble"], "--ensemble"),
        (["--source", "api"], "--source"),
    ],
)
def test_single_cli_skips_json_on_mismatch(monkeypatch, argv, flag):
    save_json, save_csv, printer, logger = _run_single(monkeypatch, *argv)

    save_json.assert_not_called()
    save_csv.assert_called_once()
    printer.assert_called_once()
    logger.warning.assert_called_once()
    assert flag in str(logger.warning.call_args)


@pytest.mark.parametrize(
    "argv",
    [[], ["--fee-rate", "0.001"], ["--optimize-risk"], ["--threshold-max", "0.02"]],
)
def test_single_cli_saves_json_with_weekly_settings(monkeypatch, argv):
    save_json, _, _, logger = _run_single(monkeypatch, *argv)

    save_json.assert_called_once()
    logger.warning.assert_not_called()


def _run_batch(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    tasks = [SymbolTask(market="jp", symbol="7203")]
    with (
        patch("src.orchestration.port_wiring.wire_ports"),
        patch.object(run_backtest_optimize_batch, "load_target_symbols", return_value=tasks),
        patch.object(run_backtest_optimize_batch, "run_optimize_batch", return_value=[]) as run,
    ):
        try:
            run_backtest_optimize_batch.main()
        except SystemExit as exc:
            return run, exc
    return run, None


@pytest.mark.parametrize(
    "argv, flag",
    [
        (["--fee-rate", "0"], "--fee-rate"),
        (["--slippage", "0"], "--slippage"),
        (["--model-type", "LightGBMModel"], "--model-type"),
        (["--ensemble"], "--ensemble"),
        (["--source", "api"], "--source"),
        (["--n-splits", "3"], "--n-splits"),
        (["--initial-cash", "500000"], "--initial-cash"),
    ],
)
def test_batch_cli_rejects_mismatch(monkeypatch, capsys, argv, flag):
    run, exc = _run_batch(monkeypatch, *argv)

    assert exc is not None, "止まらずに流れた"
    assert exc.code == 2
    run.assert_not_called()
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["--fee-rate", "0.001"], ["--optimize-risk"]])
def test_batch_cli_runs_with_weekly_settings(monkeypatch, argv):
    run, exc = _run_batch(monkeypatch, *argv)

    assert exc is None
    run.assert_called_once()
