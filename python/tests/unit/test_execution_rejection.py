"""送りの答えが断りかの判定 _is_rejected と note_if_rejected を直に確かめる（#2377）"""

import copy
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

from src.trading.execution import rejected as rejected_module
from src.trading.execution.rejected import note_if_rejected
from src.trading.execution.rejection import _is_rejected
from src.trading.execution.stats import OrderExecutionStats, _new_stats


class TestIsRejected:
    @pytest.mark.parametrize("result", [None, "ok", "rejected", ["rejected"], [], 0, 1])
    def test_non_dict_is_accepted(self, result: Any) -> None:
        assert _is_rejected(result) is False

    def test_pending_with_order_id_is_accepted(self) -> None:
        assert _is_rejected({"order_id": "X", "status": "pending"}) is False

    def test_rejected_status_with_order_id_is_rejected(self) -> None:
        assert _is_rejected({"order_id": "X", "status": "rejected"}) is True

    @pytest.mark.parametrize(
        "result",
        [
            {"order_id": None, "status": "pending"},
            {"order_id": "", "status": "pending"},
            {"status": "pending"},
            {"order_id": None, "status": "rejected"},
            {},
        ],
    )
    def test_missing_order_id_is_rejected(self, result: dict[str, Any]) -> None:
        assert _is_rejected(result) is True


class TestNoteIfRejected:
    def test_accepted_leaves_stats_unchanged(self) -> None:
        stats = _new_stats()
        before = copy.deepcopy(dict(stats))
        mock_logger = MagicMock()
        with patch.object(rejected_module, "logger", mock_logger):
            out = note_if_rejected(
                stats, "7203", "新規の買い", {"order_id": "X", "status": "pending"}
            )
        assert out is False
        assert dict(stats) == before
        mock_logger.error.assert_not_called()

    def test_non_dict_answer_leaves_stats_unchanged(self) -> None:
        stats = _new_stats()
        before = copy.deepcopy(dict(stats))
        out = note_if_rejected(stats, "7203", "新規の買い", None)
        assert out is False
        assert dict(stats) == before

    def test_rejected_counts_error_and_symbol(self) -> None:
        stats = _new_stats()
        stats["errors"] = 2
        stats["order_rejected_symbols"] = ["6758"]
        mock_logger = MagicMock()
        result = {
            "order_id": "X",
            "status": "rejected",
            "reason_code": "R1",
            "message": "残高不足",
        }
        with patch.object(rejected_module, "logger", mock_logger):
            out = note_if_rejected(stats, "7203", "新規の買い", result)
        assert out is True
        assert stats["errors"] == 3
        assert stats["order_rejected_symbols"] == ["6758", "7203"]
        mock_logger.error.assert_called_once()
        args = mock_logger.error.call_args.args
        assert args[1:] == ("新規の買い", "7203", "rejected", "R1", "残高不足")

    def test_rejected_without_order_id_counts(self) -> None:
        stats = _new_stats()
        out = note_if_rejected(stats, "9984", "予想の売り", {"order_id": "", "status": "pending"})
        assert out is True
        assert stats["errors"] == 1
        assert stats["order_rejected_symbols"] == ["9984"]

    def test_creates_order_rejected_symbols_when_missing(self) -> None:
        raw: dict[str, Any] = dict(_new_stats())
        del raw["order_rejected_symbols"]
        stats = cast(OrderExecutionStats, raw)
        out = note_if_rejected(
            stats, "7203", "新規の買い", {"order_id": None, "status": "rejected"}
        )
        assert out is True
        assert stats["errors"] == 1
        assert stats["order_rejected_symbols"] == ["7203"]
