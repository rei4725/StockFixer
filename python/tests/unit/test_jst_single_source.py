"""日本時間のタイムゾーンが utils/japan_time の JAPAN_TIMEZONE から読まれているか（#3547）"""

import inspect
from types import ModuleType

import pytest

from src.backtest import walk_forward_progress
from src.orchestration import scheduler_cutoff
from src.orchestration.jobs import settle_retry
from src.utils.japan_time import JAPAN_TIMEZONE


@pytest.mark.parametrize(
    "module",
    [settle_retry, scheduler_cutoff, walk_forward_progress],
    ids=["settle_retry", "scheduler_cutoff", "walk_forward_progress"],
)
def test_jst_reads_japan_timezone(module: ModuleType) -> None:
    assert module._JST is JAPAN_TIMEZONE
    # ZoneInfo は同じ鍵の物を使い回すので is だけでは自前の写しを見分けられない
    assert 'ZoneInfo("Asia/Tokyo")' not in inspect.getsource(module)
