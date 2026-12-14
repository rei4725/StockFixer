"""run_predict.py が選んだ道で使わない引数を黙って捨てずに断る（#3280）。

--mode を付けない呼び方で --market・--symbol を受けると、全銘柄の統合モデルの予想が
production として保存されていた。parse_args の直後に理由を返す関数で判定し、
当たれば予想も印の消しも呼ばずに parser.error（終了コード 2）で止める。
"""

import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import run_predict

_PIPE = "run_predict"


def _main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["run_predict.py", *argv])
    with ExitStack() as stack:

        def p(target, **kwargs):
            return stack.enter_context(patch(f"{_PIPE}.{target}", **kwargs))

        stack.enter_context(patch("src.orchestration.port_wiring.wire_ports"))
        mocks = {
            "run_top10": p("run_top10"),
            "run_check_accuracy": p("run_check_accuracy"),
            "run_predict_single": p("run_predict_single"),
            "run_predict_watchlist": p("run_predict_watchlist"),
            "_clear_saved_marker": p("_clear_saved_marker"),
        }
        clear = stack.enter_context(
            patch("src.orchestration.jobs.prediction_saved_marker.clear_prediction_saved_marker")
        )
        mocks["clear_prediction_saved_marker"] = clear
        try:
            run_predict.main()
        except SystemExit as exc:
            mocks["exit"] = exc
        return mocks


@pytest.mark.parametrize(
    "argv, needle",
    [
        (["--market", "jp", "--symbol", "7203"], "--mode single"),
        (["--market", "jp"], "--mode single"),
        (["--symbol", "7203"], "--mode single"),
        (["--individual", "--market", "jp", "--symbol", "7203"], "--mode single"),
        (["--mode", "watchlist", "--market", "jp"], "--mode single"),
        (["--mode", "watchlist", "--symbol", "7203"], "--mode single"),
        (["--check-accuracy", "--mode", "single"], "--check-accuracy"),
        (["--check-accuracy", "--mode", "watchlist"], "--check-accuracy"),
        (["--check-accuracy", "--market", "jp"], "--check-accuracy"),
        (["--check-accuracy", "--symbol", "7203"], "--check-accuracy"),
        (["--check-accuracy", "--individual"], "--check-accuracy"),
        (
            ["--mode", "single", "--market", "jp", "--symbol", "7203", "--individual"],
            "--individual",
        ),
        (["--mode", "watchlist", "--individual"], "--individual"),
    ],
)
def test_ignored_args_are_rejected_before_any_run(monkeypatch, capsys, argv, needle):
    mocks = _main(monkeypatch, *argv)

    assert "exit" in mocks, "止まらずに流れた"
    assert mocks["exit"].code == 2
    for name in (
        "run_top10",
        "run_check_accuracy",
        "run_predict_single",
        "run_predict_watchlist",
        "_clear_saved_marker",
        "clear_prediction_saved_marker",
    ):
        mocks[name].assert_not_called()
    assert needle in capsys.readouterr().err


def test_market_symbol_without_mode_suggests_mode_single(monkeypatch, capsys):
    mocks = _main(monkeypatch, "--market", "jp", "--symbol", "7203")

    assert mocks["exit"].code == 2
    mocks["run_top10"].assert_not_called()
    mocks["clear_prediction_saved_marker"].assert_not_called()
    assert "--mode single を付けてください" in capsys.readouterr().err


def test_no_args_runs_unified_top10(monkeypatch):
    mocks = _main(monkeypatch)

    assert "exit" not in mocks
    mocks["run_top10"].assert_called_once_with(use_individual=False)
    mocks["run_check_accuracy"].assert_not_called()


def test_individual_runs_individual_top10(monkeypatch):
    mocks = _main(monkeypatch, "--individual")

    assert "exit" not in mocks
    mocks["run_top10"].assert_called_once_with(use_individual=True)


def test_mode_single_runs_single(monkeypatch):
    mocks = _main(monkeypatch, "--mode", "single", "--market", "us", "--symbol", "AAPL")

    assert "exit" not in mocks
    mocks["_clear_saved_marker"].assert_called_once_with()
    mocks["run_predict_single"].assert_called_once_with("us", "AAPL")
    mocks["run_top10"].assert_not_called()


def test_mode_single_without_symbol_still_requires_both(monkeypatch, capsys):
    mocks = _main(monkeypatch, "--mode", "single", "--market", "us")

    assert mocks["exit"].code == 2
    mocks["run_predict_single"].assert_not_called()
    mocks["_clear_saved_marker"].assert_not_called()
    assert "必須" in capsys.readouterr().err


def test_mode_watchlist_runs_watchlist(monkeypatch):
    mocks = _main(monkeypatch, "--mode", "watchlist")

    assert "exit" not in mocks
    mocks["_clear_saved_marker"].assert_called_once_with()
    mocks["run_predict_watchlist"].assert_called_once_with()
    mocks["run_top10"].assert_not_called()


def test_check_accuracy_runs_accuracy(monkeypatch):
    mocks = _main(monkeypatch, "--check-accuracy")

    assert "exit" not in mocks
    mocks["run_check_accuracy"].assert_called_once_with()
    mocks["run_top10"].assert_not_called()
    mocks["_clear_saved_marker"].assert_not_called()


@pytest.mark.parametrize(
    "mode, market, symbol, individual, check_accuracy, rejected",
    [
        (None, None, None, False, False, False),
        (None, None, None, True, False, False),
        ("single", "us", "AAPL", False, False, False),
        ("watchlist", None, None, False, False, False),
        (None, None, None, False, True, False),
        (None, "jp", "7203", False, False, True),
        (None, "jp", None, False, False, True),
        (None, None, "7203", False, False, True),
        (None, "jp", "7203", True, False, True),
        ("watchlist", "jp", None, False, False, True),
        ("watchlist", None, "7203", False, False, True),
        ("single", None, None, False, True, True),
        ("watchlist", None, None, False, True, True),
        (None, "jp", None, False, True, True),
        (None, None, "7203", False, True, True),
        (None, None, None, True, True, True),
        ("single", "jp", "7203", True, False, True),
        ("watchlist", None, None, True, False, True),
    ],
)
def test_ignored_args_error(mode, market, symbol, individual, check_accuracy, rejected):
    message = run_predict.ignored_args_error(
        mode=mode,
        market=market,
        symbol=symbol,
        individual=individual,
        check_accuracy=check_accuracy,
    )
    assert (message is not None) is rejected
