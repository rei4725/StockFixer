"""run_backtest.py の Walk-Forward の枝が期間の指定を黙って捨てないこと（#3258）。

WF は銘柄の全期間を分割して流し、期間の絞りを受け取らない。--walk-forward と
--start-date か --end-date を一緒に受けたら、流さずに理由を stderr に出して終了コード 2 で止める。
"""

import sys
from unittest.mock import patch

import pandas as pd
import pytest

from src.orchestration import port_wiring


def _run(monkeypatch, *args):
    import run_backtest as cli

    monkeypatch.setattr(sys, "argv", ["run_backtest.py", "--symbol", "7203", *args])
    with (
        patch.object(port_wiring, "wire_ports"),
        patch.object(
            cli, "run_backtest_walk_forward", return_value=(None, None, pd.DataFrame())
        ) as mock_wf,
        patch.object(
            cli, "run_backtest_single", return_value=(pd.DataFrame(), {}, pd.DataFrame())
        ) as mock_single,
        patch.object(cli, "save_backtest_results") as mock_save,
        patch.object(cli, "print_backtest_metrics"),
    ):
        cli.main()
    return mock_wf, mock_single, mock_save


@pytest.mark.parametrize(
    "period",
    [
        ("--start-date", "2024-01-01"),
        ("--end-date", "2024-12-31"),
        ("--start-date", "2024-01-01", "--end-date", "2024-12-31"),
    ],
)
def test_walk_forward_with_period_is_rejected_with_exit_code_2(monkeypatch, capsys, period):
    import run_backtest as cli

    with (
        patch.object(cli, "run_backtest_walk_forward") as mock_wf,
        patch.object(cli, "run_backtest_single") as mock_single,
        patch.object(cli, "save_backtest_results") as mock_save,
    ):
        with pytest.raises(SystemExit) as exc:
            _run_raw(monkeypatch, cli, "--walk-forward", *period)

    assert exc.value.code == 2
    mock_wf.assert_not_called()
    mock_single.assert_not_called()
    mock_save.assert_not_called()
    err = capsys.readouterr().err
    assert "Walk-Forward" in err
    assert "期間" in err


def _run_raw(monkeypatch, cli, *args):
    monkeypatch.setattr(sys, "argv", ["run_backtest.py", "--symbol", "7203", *args])
    with patch.object(port_wiring, "wire_ports"):
        cli.main()


def test_walk_forward_without_period_calls_walk_forward_as_before(monkeypatch):
    mock_wf, mock_single, mock_save = _run(monkeypatch, "--walk-forward", "--n-splits", "3")

    mock_wf.assert_called_once()
    mock_single.assert_not_called()
    kwargs = mock_wf.call_args.kwargs
    assert kwargs["n_splits"] == 3
    assert kwargs["market"] == "jp"
    assert kwargs["symbol"] == "7203"
    assert "start_date" not in kwargs
    assert "end_date" not in kwargs
    mock_save.assert_called_once()


def test_single_period_mode_with_period_runs_as_before(monkeypatch):
    mock_wf, mock_single, mock_save = _run(
        monkeypatch, "--start-date", "2024-01-01", "--end-date", "2024-12-31"
    )

    mock_wf.assert_not_called()
    mock_single.assert_called_once()
    kwargs = mock_single.call_args.kwargs
    assert kwargs["start_date"] == "2024-01-01"
    assert kwargs["end_date"] == "2024-12-31"
    assert kwargs["train_ratio"] == 0.8
    mock_save.assert_called_once()


@pytest.mark.parametrize(
    "walk_forward, start, end, rejected",
    [
        (True, "2024-01-01", None, True),
        (True, None, "2024-12-31", True),
        (True, None, None, False),
        (False, "2024-01-01", "2024-12-31", False),
    ],
)
def test_walk_forward_period_error(walk_forward, start, end, rejected):
    import run_backtest as cli

    message = cli.walk_forward_period_error(walk_forward, start, end)
    assert (message is not None) is rejected
