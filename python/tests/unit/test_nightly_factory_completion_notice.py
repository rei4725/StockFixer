"""run_nightly_strategy_factory の完了の知らせに渡す値のテスト（#2641）。

固めるのは次の4つ:
- 対照（is_control）は best に選ばれない
- 候補が0件の回は best_label="-"・best_sharpe=0.0・report_hashes=[]
- report_hashes は合格（gate_passed）の候補の hypothesis_hash だけ
- send_factory_completion が投げてもジョブは投げない

best をどの物差し（sharpe_ratio / portfolio_sharpe_ratio）で選ぶかは固めない。
候補は両方の物差しの大小の順がそろうように作る。
"""

from unittest.mock import MagicMock, patch

from src.backtest.types import FactoryBatchResult, FactoryEvaluation, FactoryHypothesis
from src.domain.types import SymbolTask


def _hyp(rule: str, window: int, is_control: bool = False) -> FactoryHypothesis:
    return FactoryHypothesis(
        rule_spec={"type": "atomic", "rule": rule, "params": {"window": window}},
        market="jp",
        is_control=is_control,
    )


def _eval(hyp: FactoryHypothesis, sharpe: float, passed: bool) -> FactoryEvaluation:
    # sharpe_ratio と portfolio_sharpe_ratio の大小の順をそろえる
    return FactoryEvaluation(
        hypothesis=hyp,
        sharpe_ratio=sharpe,
        portfolio_sharpe_ratio=sharpe,
        gate_passed=passed,
    )


def _run(batch_result: FactoryBatchResult, send: MagicMock) -> None:
    from src.orchestration.scheduler import run_nightly_strategy_factory

    with (
        patch(
            "src.watchlist.batch_runner.load_target_symbols",
            return_value=[SymbolTask(market="jp", symbol="7203")],
        ),
        patch("src.backtest.factory.run_factory_batch", return_value=batch_result),
        patch("src.infrastructure.llm.factory.get_text_review_port", return_value=None),
        patch("src.reporting.discord.discord_utils.send_factory_completion", send),
        patch("src.reporting.discord.discord_utils.send_factory_failure") as failure,
    ):
        run_nightly_strategy_factory(force=True, market="jp", budget=3, seed=1)
    failure.assert_not_called()


def test_completion_excludes_control_and_reports_only_passed() -> None:
    control = _eval(_hyp("ma_cross", 5, is_control=True), sharpe=3.0, passed=True)
    best = _eval(_hyp("rsi_reversal", 14), sharpe=1.5, passed=False)
    passed = _eval(_hyp("breakout", 20), sharpe=0.8, passed=True)
    result = FactoryBatchResult(
        market="jp", evaluated=[control, best, passed], champion_sharpe=1.2, pbo=0.25
    )
    send = MagicMock()

    _run(result, send)

    send.assert_called_once()
    kwargs = send.call_args.kwargs
    assert kwargs["market"] == "jp"
    assert kwargs["evaluated"] == 2
    assert kwargs["passed"] == 1
    assert kwargs["champion_sharpe"] == 1.2
    assert kwargs["pbo"] == 0.25
    assert kwargs["best_label"] == best.hypothesis.label
    assert kwargs["best_label"] != control.hypothesis.label
    assert kwargs["best_sharpe"] == 1.5
    assert kwargs["report_hashes"] == [passed.hypothesis.hypothesis_hash]


def test_completion_with_no_candidates_uses_placeholders() -> None:
    control = _eval(_hyp("ma_cross", 5, is_control=True), sharpe=3.0, passed=True)
    result = FactoryBatchResult(market="jp", evaluated=[control])
    send = MagicMock()

    _run(result, send)

    send.assert_called_once()
    kwargs = send.call_args.kwargs
    assert kwargs["evaluated"] == 0
    assert kwargs["passed"] == 0
    assert kwargs["best_label"] == "-"
    assert kwargs["best_sharpe"] == 0.0
    assert kwargs["report_hashes"] == []


def test_completion_notice_error_does_not_fail_job() -> None:
    candidate = _eval(_hyp("breakout", 20), sharpe=0.8, passed=True)
    result = FactoryBatchResult(market="jp", evaluated=[candidate])
    send = MagicMock(side_effect=RuntimeError("webhook down"))

    _run(result, send)  # 投げない

    send.assert_called_once()
