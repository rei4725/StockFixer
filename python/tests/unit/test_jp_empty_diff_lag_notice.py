"""東証の営業日の足が欠けた jp 銘柄を、[1/6] の回に1通の知らせにまとめるテスト（#2320）"""

from unittest.mock import patch

from src.domain.types import BatchResult, StaleBarLag
from src.orchestration.jobs.unavailable_gates import _raise_if_fetch_mostly_unavailable

_GATES = "src.orchestration.jobs.unavailable_gates"
_LABEL = "[1/6] データ取得の jp の営業日の足の欠け"


def _notices(batch: BatchResult, total: int = 100) -> list[tuple[str, str]]:
    with patch(f"{_GATES}._notify_stage_failure") as notify:
        _raise_if_fetch_mostly_unavailable(total, batch)
    return [(call.args[0], str(call.args[1])) for call in notify.call_args_list]


def test_lagging_jp_symbols_make_one_notice():
    """欠けた jp の銘柄が1件以上の回は、件数と先頭の銘柄・最新の足・遅れつきの知らせが1通出る"""
    batch = BatchResult(
        succeeded=[object()] * 100,
        stale_bar_lags=[
            StaleBarLag("jp", "7203", "2026-10-21", 1),
            StaleBarLag("jp", "1333", "2026-10-20", 2),
        ],
    )

    notices = _notices(batch)

    assert len(notices) == 1
    label, message = notices[0]
    assert label == _LABEL
    assert "2 件" in message
    assert "対象 100" in message
    assert "jp_1333（最新の足 2026-10-20、2営業日）" in message
    assert message.index("jp_1333") < message.index("jp_7203")


def test_no_lagging_symbols_add_no_notice():
    """欠けた jp の銘柄が0件の回は、知らせが出ない"""
    batch = BatchResult(succeeded=[object()] * 100)

    assert _notices(batch) == []


def test_notice_lists_only_head_symbols():
    """銘柄は先頭だけを並べ、残りは「ほか」とする"""
    lags = [StaleBarLag("jp", f"S{i}", "2026-10-21", 1) for i in range(6)]
    batch = BatchResult(succeeded=[object()] * 100, stale_bar_lags=lags)

    ((_, message),) = _notices(batch)

    assert "6 件" in message
    assert "jp_S4" in message and "jp_S5" not in message
    assert "ほか" in message
