"""16:30 のルールの新規買いの判定の部品を、rule_execution を通さずに直に見る（#3948）"""

from unittest.mock import MagicMock

import pytest

from config.settings import CORRELATION_ENC_THRESHOLD, CORRELATION_WINDOW_DAYS
from src.trading.execution.gate_record import RuleGateRecord
from src.trading.rule_buy_checks import _stopped_buy_reason, _str_or_none, corr_blocks_candidate
from src.trading.types import CorrelationGateResult


def _evaluate(is_allowed: bool) -> MagicMock:
    """決まった判定を返し、呼ばれた引数を残す偽の相関ゲート。"""
    gate = CorrelationGateResult(
        is_allowed=is_allowed,
        enc=None,
        enc_threshold=CORRELATION_ENC_THRESHOLD,
        avg_correlation=None,
        n_symbols=None,
    )
    return MagicMock(return_value=gate)


class TestStrOrNone:
    @pytest.mark.parametrize("value", ["ENC閾値未満", ""])
    def test_string_is_kept(self, value):
        assert _str_or_none(value) == value

    @pytest.mark.parametrize("value", [None, 0, 1.5, MagicMock()])
    def test_non_string_becomes_none(self, value):
        assert _str_or_none(value) is None


class TestStoppedBuyReason:
    @pytest.mark.parametrize("risk_gate_allowed", [None, True, False])
    def test_step_error_comes_first(self, risk_gate_allowed):
        record = RuleGateRecord(
            market="jp",
            allow_new_buys=True,
            risk_gate_allowed=risk_gate_allowed,
            new_buy_step_error="RuntimeError('x')",
        )
        assert _stopped_buy_reason(record) == "new_buy_step_error"

    def test_risk_gate_comes_before_allow_new_buys(self):
        record = RuleGateRecord(market="jp", allow_new_buys=False, risk_gate_allowed=False)
        assert _stopped_buy_reason(record) == "risk_gate"

    @pytest.mark.parametrize("risk_gate_allowed", [None, True])
    def test_allow_new_buys_when_gate_did_not_stop(self, risk_gate_allowed):
        """ゲートを判定しなかった日（None）は、ゲートで止めた日に数えない。"""
        record = RuleGateRecord(
            market="jp", allow_new_buys=False, risk_gate_allowed=risk_gate_allowed
        )
        assert _stopped_buy_reason(record) == "allow_new_buys"


class TestCorrBlocksCandidate:
    @pytest.mark.parametrize("kept", [[], ()])
    def test_empty_kept_is_not_measured(self, kept):
        """ゲートが止める判定を返す形でも、kept が空なら呼ばずに通す。"""
        evaluate = _evaluate(is_allowed=False)
        assert corr_blocks_candidate(kept, "7203.T", "jp", evaluate) is False
        evaluate.assert_not_called()

    @pytest.mark.parametrize("symbol", ["7203.T", "7203"])
    @pytest.mark.parametrize(
        ("kept", "expected"),
        [
            (["6501", "6758"], ["6501", "6758", "7203"]),
            (["9984"], ["7203", "9984"]),  # 渡す一覧は銘柄の順に並ぶ
            (["6758", "7203"], ["6758", "7203"]),  # もう入っている銘柄は重ねない
        ],
    )
    def test_candidate_is_added_without_suffix(self, symbol, kept, expected):
        evaluate = _evaluate(is_allowed=True)
        before = list(kept)
        corr_blocks_candidate(kept, symbol, "jp", evaluate)
        evaluate.assert_called_once_with(
            expected,
            "jp",
            window=CORRELATION_WINDOW_DAYS,
            enc_threshold=CORRELATION_ENC_THRESHOLD,
        )
        assert kept == before  # 呼び手の一覧は書き換えない

    @pytest.mark.parametrize(("is_allowed", "blocked"), [(True, False), (False, True)])
    def test_returns_opposite_of_is_allowed(self, is_allowed, blocked):
        evaluate = _evaluate(is_allowed=is_allowed)
        assert corr_blocks_candidate(["6758"], "7203.T", "jp", evaluate) is blocked
