"""週の最適化の補完が止まった知らせの「残りの見込み」の行 _backlog_line の枝（#2578）"""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

import pytest

from src.orchestration import scheduler_cap_notice

_LOAD = "src.orchestration.scheduler_cap_notice._load_backlog"


@pytest.mark.parametrize(
    ("backlog", "expected"),
    [
        # 29 × 5 / 7 = 20.71… を切り上げて 21 時間。いちばん古い日を足す
        (
            (5, 7, date(2026, 11, 28)),
            "残り 5 / 7 銘柄（あと約 21 時間の見込み）、いちばん古い最適化は 2026-11-28",
        ),
        # 対象が0銘柄なら割らずに0時間
        ((0, 0, None), "残り 0 / 0 銘柄（あと約 0 時間の見込み）"),
        # 29 × 1 / 300 = 0.0966… を切り上げて 1 時間
        ((1, 300, None), "残り 1 / 300 銘柄（あと約 1 時間の見込み）"),
    ],
    ids=["oldest-date", "no-targets", "ceil-to-one-hour"],
)
def test_backlog_line_text(backlog, expected):
    with patch(_LOAD, return_value=backlog):
        assert scheduler_cap_notice._backlog_line() == expected


def test_backlog_line_when_count_fails():
    """残りを数えられなくても例外を投げず、数えられなかった文を返す（#2799）"""
    with patch(_LOAD, side_effect=RuntimeError("db down")):
        assert scheduler_cap_notice._backlog_line() == "残りの銘柄は数えられなかった"


def test_optimization_detail_when_count_fails():
    """数えられない日でも、知らせの本文は1行目がその文で、続きの文が残る（#2799）"""
    with patch(_LOAD, side_effect=RuntimeError("db down")):
        lines = scheduler_cap_notice._optimization_detail().split("\n")
    assert lines[0] == "残りの銘柄は数えられなかった"
    assert "前の週の閾値と SL/TP のまま" in lines[1]
