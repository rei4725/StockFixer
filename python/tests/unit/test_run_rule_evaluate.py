"""run_rule_evaluate.py の終了コード・知らせ・既定の期間（#1459）。"""

from datetime import date
from unittest.mock import MagicMock, patch

import pytest
import run_rule_evaluate


def _summary(errors: int) -> dict[str, int]:
    return {"evaluated": 10, "effective": 4, "skipped": 1, "errors": errors}


def _run(argv: list[str], errors: int) -> tuple[int, MagicMock, MagicMock]:
    evaluate = MagicMock(return_value=_summary(errors))
    notify = MagicMock()
    with patch("src.orchestration.port_wiring.wire_ports"), patch.object(
        run_rule_evaluate, "evaluate_all_symbols", evaluate
    ), patch.object(run_rule_evaluate, "print_rule_summary"), patch(
        "src.reporting.discord.discord_utils.send_rule_evaluation_completion", notify
    ), patch(
        "src.utils.japan_time.now_jst", return_value=MagicMock(date=lambda: date(2026, 11, 1))
    ), patch(
        "config.execution.RULE_EVAL_START", None
    ), patch(
        "config.execution.RULE_EVAL_END", None
    ), patch(
        "config.execution.RULE_EVAL_YEARS", 3
    ):
        rc = run_rule_evaluate.main(argv)
    return rc, evaluate, notify


def test_errors_exit_one_and_notify_errors() -> None:
    rc, _, notify = _run(["--market", "jp"], errors=2)

    assert rc == 1
    notify.assert_called_once()
    assert notify.call_args.kwargs["errors"] == 2


def test_no_errors_exit_zero() -> None:
    rc, _, notify = _run(["--market", "jp"], errors=0)

    assert rc == 0
    assert notify.call_args.kwargs["errors"] == 0


def test_default_window_matches_weekly_job() -> None:
    _, evaluate, _ = _run(["--market", "jp"], errors=0)

    kwargs = evaluate.call_args.kwargs
    assert kwargs["backtest_start"] == "2023-11-01"
    assert kwargs["backtest_end"] == "2026-11-01"


def test_explicit_window_is_used_as_is() -> None:
    _, evaluate, _ = _run(
        ["--market", "jp", "--start", "2021-01-01", "--end", "2025-01-01"], errors=0
    )

    kwargs = evaluate.call_args.kwargs
    assert kwargs["backtest_start"] == "2021-01-01"
    assert kwargs["backtest_end"] == "2025-01-01"


def test_no_discord_still_exits_one_on_errors() -> None:
    rc, _, notify = _run(["--market", "jp", "--no-discord"], errors=2)

    assert rc == 1
    notify.assert_not_called()


def test_show_only_does_not_evaluate() -> None:
    with patch("src.orchestration.port_wiring.wire_ports"), patch.object(
        run_rule_evaluate, "evaluate_all_symbols"
    ) as evaluate, patch.object(run_rule_evaluate, "print_rule_summary") as show:
        rc = run_rule_evaluate.main(["--market", "jp", "--show-only"])

    assert rc == 0
    show.assert_called_once_with("jp")
    evaluate.assert_not_called()


_WATCHLIST = ["6920", "9984"]


def _error(argv: list[str]) -> str | None:
    args = run_rule_evaluate.parse_args(argv)
    return run_rule_evaluate.rule_evaluate_write_error(args, _WATCHLIST)


def test_write_error_refuses_symbols_outside_watchlist() -> None:
    message = _error(["--market", "jp", "--symbols", "6920", "7203"])

    assert message is not None
    assert "7203" in message
    assert "run_rule_backtest.py" in message


def test_write_error_refuses_costs_and_stop_loss_unlike_weekly_job() -> None:
    for extra in (
        ["--fee-rate", "0"],
        ["--slippage", "0"],
        ["--stop-loss", "0.1"],
        ["--no-stop-loss"],
        ["--initial-cash", "500000"],
    ):
        message = _error(["--market", "jp", *extra])
        assert message is not None, extra
        assert extra[0] in message
        assert "run_rule_backtest.py" in message


def test_write_error_allows_weekly_job_arguments() -> None:
    allowed = (
        ["--market", "jp"],
        ["--market", "jp", "--symbols", "6920", "9984"],
        [
            "--market",
            "jp",
            "--initial-cash",
            "1000000",
            "--fee-rate",
            "0.001",
            "--slippage",
            "0.001",
            "--stop-loss",
            "0.07",
        ],
        ["--market", "jp", "--show-only", "--symbols", "7203", "--no-stop-loss"],
        ["--market", "jp", "--start", "2021-01-01", "--end", "2025-01-01"],
    )
    for argv in allowed:
        assert _error(argv) is None, argv


def test_defaults_match_evaluate_all_symbols() -> None:
    import inspect

    from src.backtest.rule_selector import evaluate_all_symbols

    params = inspect.signature(evaluate_all_symbols).parameters
    args = run_rule_evaluate.parse_args([])
    assert args.initial_cash == params["initial_cash"].default
    assert args.fee_rate == params["fee_rate"].default
    assert args.slippage == params["slippage"].default
    assert args.stop_loss == params["stop_loss_pct"].default


def test_refused_arguments_exit_two_without_evaluating() -> None:
    for extra in (["--symbols", "6920", "7203"], ["--fee-rate", "0"], ["--no-stop-loss"]):
        with patch("src.orchestration.port_wiring.wire_ports"), patch.object(
            run_rule_evaluate, "evaluate_all_symbols"
        ) as evaluate, patch.object(run_rule_evaluate, "print_rule_summary"), patch.object(
            run_rule_evaluate, "load_rule_watchlist", return_value=_WATCHLIST
        ):
            with pytest.raises(SystemExit) as exc:
                run_rule_evaluate.main(["--market", "jp", "--no-discord", *extra])

        assert exc.value.code == 2, extra
        evaluate.assert_not_called()


def test_symbols_inside_watchlist_are_evaluated() -> None:
    evaluate = MagicMock(return_value=_summary(0))
    with patch("src.orchestration.port_wiring.wire_ports"), patch.object(
        run_rule_evaluate, "evaluate_all_symbols", evaluate
    ), patch.object(run_rule_evaluate, "print_rule_summary"), patch.object(
        run_rule_evaluate, "load_rule_watchlist", return_value=_WATCHLIST
    ) as load:
        rc = run_rule_evaluate.main(["--market", "jp", "--no-discord", "--symbols", "6920"])

    assert rc == 0
    load.assert_called_once_with("jp")
    assert evaluate.call_args.kwargs["symbols"] == ["6920"]


def test_missing_errors_key_treated_as_zero() -> None:
    evaluate = MagicMock(return_value={"evaluated": 1, "effective": 0, "skipped": 0})
    with patch("src.orchestration.port_wiring.wire_ports"), patch.object(
        run_rule_evaluate, "evaluate_all_symbols", evaluate
    ), patch.object(run_rule_evaluate, "print_rule_summary"):
        rc = run_rule_evaluate.main(["--market", "jp", "--no-discord"])

    assert rc == 0
