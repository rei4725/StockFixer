"""レジームの日次の損切り判定が抜けた営業日の知らせ（#3199）"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest
import run_scheduler

from src.orchestration.scheduler_queue import SchedulerQueueManager

_JST = ZoneInfo("Asia/Tokyo")
_SEND = "src.reporting.discord.discord_utils.send_webhook_text"
_JOB = "regime_leverage_daily_margin"
_WED, _THU = "2026-10-21", "2026-10-22"


def _at(day: int, hour: int = 7, minute: int = 0) -> datetime:
    return datetime(2026, 10, day, hour, minute, tzinfo=_JST)


def _event(day: str, status: str) -> dict[str, Any]:
    return {
        "job_id": _JOB,
        "reason": "scheduled",
        "status": status,
        "period_key": day,
        "run_id": f"run-{day}",
        "boot_id": "old-boot",
        "started_at": f"{day}T07:30:00+00:00",
        "finished_at": f"{day}T07:31:00+00:00",
    }


def _ran(day: str, status: str = "success") -> list[dict[str, Any]]:
    return [_event(day, "started"), _event(day, status)]


def _fine_until(last_day: int) -> list[dict[str, Any]]:
    """10/1 の古い記録と、10/16（金）から last_day まで毎営業日成功した記録"""
    events = _ran("2026-10-01")
    for day in (16, *range(19, last_day + 1)):
        events += _ran(f"2026-10-{day}")
    return events


def _manager(
    tmp_path: Path, events: list[dict[str, Any]], *, write: bool = True
) -> SchedulerQueueManager:
    """本番の欄のまま、関数だけ差し替える。"""
    config = {**run_scheduler.SCHEDULE_CONFIG[_JOB], "func": MagicMock()}
    state_path = tmp_path / "state.json"
    if write:
        state_path.write_text(json.dumps({"events": events}), encoding="utf-8")
    return SchedulerQueueManager({_JOB: config}, state_file_path=str(state_path))


def _sent_texts(manager: SchedulerQueueManager, *times: datetime) -> list[str]:
    with patch(_SEND, return_value=True) as send:
        for now in times:
            run_scheduler._recover_job(manager, _JOB, now)
    return [call.args[0] for call in send.call_args_list]


@pytest.mark.parametrize(
    ("thursday", "word"),
    [([], "動かなかった"), (_ran(_THU, "error"), "失敗した")],
)
def test_missed_day_is_told_once(tmp_path, thursday, word):
    # 木曜の回が1度も動かない・失敗したまま、金曜の朝に起き直した
    manager = _manager(tmp_path, _fine_until(21) + thursday)
    # 今日の 07:30 の回の補完が動き出す前（定時＋30分）のポーリングだけを見る
    texts = _sent_texts(manager, _at(23), _at(23, minute=5), _at(23, minute=10))

    assert len(texts) == 1
    assert "レジームの日次の損切り判定" in texts[0]
    assert _THU in texts[0]
    assert _WED not in texts[0]
    assert any(_THU in line and word in line for line in texts[0].splitlines())
    manager.schedule_config[_JOB]["func"].assert_not_called()


def test_no_second_notice_after_restart(tmp_path):
    manager = _manager(tmp_path, _fine_until(21))
    first = _sent_texts(manager, _at(23))
    restarted = _manager(tmp_path, [], write=False)
    second = _sent_texts(restarted, _at(23, minute=5), _at(23, minute=10))

    assert len(first) == 1
    assert second == []


def test_message_says_what_is_late(tmp_path):
    manager = _manager(tmp_path, _fine_until(21))
    text = _sent_texts(manager, _at(23))[0]

    assert "やり直さない" in text
    assert "古い順に判定" in text
    assert "遅れて" in text
    assert "保有が無ければ" in text


def test_no_notice_when_every_day_succeeded(tmp_path):
    manager = _manager(tmp_path, _fine_until(22))
    assert _sent_texts(manager, _at(23)) == []


def test_backfill_judgement_is_unchanged(tmp_path):
    manager = _manager(tmp_path, _fine_until(21))
    _sent_texts(manager, _at(23))

    assert "backfill" not in run_scheduler.SCHEDULE_CONFIG[_JOB]
    assert manager.get_missed_past_periods(_JOB, lookback_days=2, now=_at(23)) == []
    assert manager.get_execution_count(_JOB, _THU) == 0
