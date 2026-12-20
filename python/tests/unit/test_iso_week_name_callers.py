"""ISO 週の名前を作る3か所が、年をまたぐ週と1桁の週で今の名前のままであること（#3719）"""

import json
import os
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.backtest.walk_forward_progress import week_key_at  # noqa: E402
from src.orchestration.scheduler_queue import SchedulerQueueManager  # noqa: E402
from src.prediction.shadow_record import (  # noqa: E402
    save_weekly_shadow_record,
    weekly_shadow_record_path,
)

_JST = ZoneInfo("Asia/Tokyo")


def test_week_key_at_year_crossing_week():
    # 2027-01-01 は金曜で、ISO では 2026 年の第53週
    assert week_key_at(datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)) == "2026-W53"


def test_build_period_key_weekly_first_week_of_year(tmp_path):
    from run_scheduler import SCHEDULE_CONFIG

    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({"events": []}), encoding="utf-8")
    manager = SchedulerQueueManager(SCHEDULE_CONFIG, state_file_path=str(state_path))
    moment = datetime(2027, 1, 4, 9, 0, tzinfo=_JST)
    assert manager._build_period_key({"period": "weekly"}, moment) == "2027-W01"


def test_weekly_shadow_record_path_pads_single_digit_week(tmp_path):
    path = weekly_shadow_record_path(datetime(2026, 1, 5, tzinfo=timezone.utc), str(tmp_path))
    assert path.name == "2026-W02.json"


def test_save_weekly_shadow_record_week_value_pads_single_digit_week(tmp_path):
    now = datetime(2026, 1, 5, tzinfo=timezone.utc)
    dest = save_weekly_shadow_record({}, now=now, results_dir=str(tmp_path))
    with open(dest, encoding="utf-8") as fh:
        payload = json.load(fh)
    assert payload["week"] == "2026-W02"
    assert os.path.basename(dest) == "2026-W02.json"
