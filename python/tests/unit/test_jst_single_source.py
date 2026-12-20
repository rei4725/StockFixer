"""日本時間のタイムゾーンが utils/japan_time の JAPAN_TIMEZONE から読まれているか（#3547・#3720）"""

import inspect
from types import ModuleType

import pytest

from src.backtest import walk_forward_progress
from src.orchestration import scheduler_cutoff
from src.orchestration.jobs import common, settle_retry
from src.prediction import challenger_window
from src.trading.regime_leverage_strategy import service as regime_leverage_service
from src.utils.japan_time import JAPAN_TIMEZONE


@pytest.mark.parametrize(
    "module",
    [
        settle_retry,
        scheduler_cutoff,
        walk_forward_progress,
        challenger_window,
        regime_leverage_service,
    ],
    ids=[
        "settle_retry",
        "scheduler_cutoff",
        "walk_forward_progress",
        "challenger_window",
        "regime_leverage_service",
    ],
)
def test_jst_reads_japan_timezone(module: ModuleType) -> None:
    assert module._JST is JAPAN_TIMEZONE
    # ZoneInfo は同じ鍵の物を使い回すので is だけでは自前の写しを見分けられない
    assert 'ZoneInfo("Asia/Tokyo")' not in inspect.getsource(module)


def test_jobs_common_has_no_own_jst() -> None:
    source = inspect.getsource(common)
    assert 'ZoneInfo("Asia/Tokyo")' not in source
    assert "_JST_NAME" not in source
