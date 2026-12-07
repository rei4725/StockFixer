"""仮の入れ替えの見張りで、飛ばした日の知らせを送った後に印を保存できなかった回のテスト（#2801）。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.orchestration.jobs import backtest_promotion_watch as pw
from src.prediction.backtest_promotion import WATCH_TRADING_DAYS
from src.prediction.types import BacktestPromotionState

_SEND = "src.reporting.discord.notifications_backtest_watch.send_backtest_promotion_watch_waiting"


def _state_and_result() -> tuple[BacktestPromotionState, dict]:
    watch = {
        "version": "9.9.9",
        "swapped_at": "2026-10-01T22:00:00+09:00",
        "swap_date": "2026-10-01",
        "backups": ["models/a.joblib.bak"],
    }
    skipped = [f"2026-10-{d:02d}" for d in range(2, 2 + WATCH_TRADING_DAYS)]
    verdict = {"version": "9.9.9", "scored_days": 0, "judged": False, "skipped_days": skipped}
    return BacktestPromotionState(watch=watch), {"watch": verdict}


def test_notice_save_failure_is_logged_and_does_not_raise():
    state, result = _state_and_result()
    send = MagicMock(return_value=True)
    save = MagicMock(side_effect=OSError("ディスクに書けない"))

    with (
        patch(_SEND, send),
        patch.object(pw, "save_state", save),
        patch.object(pw, "logger") as logger,
    ):
        pw._notify_skipped_days(state, result)

    send.assert_called_once_with(result)
    save.assert_called_once_with(state)
    logger.error.assert_called_once()
    assert "印を保存できなかった" in logger.error.call_args[0][0]
    assert logger.error.call_args.kwargs.get("exc_info") is True
    # 知らせは送れたので、この回の報告には送れた印が載る
    assert result["watch"]["skipped_days_notified"] is True
    # 見張りと判定の中身は消さない
    assert state.watch is not None
    assert state.watch["backups"] == ["models/a.joblib.bak"]
    assert result["watch"]["judged"] is False
    assert result["watch"]["scored_days"] == 0
