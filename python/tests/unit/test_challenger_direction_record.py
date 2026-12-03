"""Challenger の影の予想の市場ごとの向きの数を日ごとに残すテスト（#2505）"""

import json
import os
from contextlib import ExitStack
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.prediction.types import PredictionResult

_SHADOW = "src.prediction.shadow_evaluation"
_RECORD = "src.orchestration.jobs.challenger_direction_record"
_ERROR_TEXT = "Challenger の予想の向きの日次の記録を書けず"


def _row(market: str, symbol: str, diff_ratio) -> PredictionResult:
    return PredictionResult(
        market=market,
        symbol=symbol,
        current_price=100.0,
        avg_pred_price=100.0,
        diff_ratio=diff_ratio,
        model_count=2,
    )


def _run_stage(caplog, rows, extra_patches=()):
    from src.orchestration.jobs.challenger_shadow import run_challenger_shadow_stage

    with ExitStack() as stack:
        output = stack.enter_context(
            patch("src.prediction.prediction_pipeline.output_top_worst_results")
        )
        stack.enter_context(patch(f"{_SHADOW}.predict_with_challenger_unified", return_value=rows))
        stack.enter_context(patch(f"{_SHADOW}.available_unified_challengers", return_value=[]))
        notify = stack.enter_context(
            patch("src.orchestration.jobs.challenger_shadow.notify_prediction_errors")
        )
        for p in extra_patches:
            stack.enter_context(p)
        with caplog.at_level("INFO"):
            run_challenger_shadow_stage()
    return output, notify


def _errors(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "ERROR" and _ERROR_TEXT in r.getMessage()
    ]


def _mixed_rows():
    return [_row("jp", f"{i:04d}", 0.01) for i in range(20)] + [
        _row("us", "AAPL", 0.02),
        _row("us", "MSFT", 0.0),
        _row("us", "NVDA", -0.01),
    ]


class TestChallengerDirectionRecordFromStage:
    def test_stage_writes_direction_counts_and_biased_markets(self, caplog):
        """予想があった日に results/challenger_direction/<日付>.json が1件書かれる"""
        from src.utils.data_path_utils import get_results_dir

        _run_stage(caplog, _mixed_rows())

        record_dir = os.path.join(get_results_dir(), "challenger_direction")
        files = os.listdir(record_dir)
        assert len(files) == 1
        with open(os.path.join(record_dir, files[0]), encoding="utf-8") as f:
            payload = json.load(f)
        assert files[0] == f"{payload['date']}.json"
        assert payload["recorded_at"]
        assert payload["direction_counts"] == {
            "jp": {"total": 20, "up": 20, "down": 0, "zero": 0},
            "us": {"total": 3, "up": 1, "down": 1, "zero": 1},
        }
        assert payload["biased_markets"] == ["jp"]
        assert _errors(caplog) == []

    def test_unwritable_dir_does_not_stop_stage(self, caplog, tmp_path):
        """置き場が書けなくても段は止まらず、logger.error が1行出る"""
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")
        rows = _mixed_rows()
        output, notify = _run_stage(
            caplog,
            rows,
            extra_patches=[
                patch(f"{_RECORD}.get_challenger_direction_dir", return_value=str(blocker))
            ],
        )

        output.assert_called_once()
        assert output.call_args.args[0] == rows
        notify.assert_called_once()
        assert len(_errors(caplog)) == 1

    def test_broken_rows_do_not_stop_stage(self, caplog):
        """中身が壊れた行でも段は止まらず、logger.error が1行出る"""
        rows = [_row("jp", f"{i:04d}", "not-a-number") for i in range(20)]
        output, notify = _run_stage(caplog, rows)

        output.assert_called_once()
        notify.assert_called_once()
        assert len(_errors(caplog)) == 1
        assert any("完了: 20 銘柄" in r.getMessage() for r in caplog.records)


class TestWriteChallengerDirectionRecord:
    def test_same_day_is_overwritten(self, tmp_path):
        """同じ日のやり直しは上書きする"""
        from src.orchestration.jobs.challenger_direction_record import (
            write_challenger_direction_record,
        )

        now = datetime(2026, 12, 3, 9, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
        write_challenger_direction_record(_mixed_rows(), out_dir=str(tmp_path), now=now)
        path = write_challenger_direction_record(
            [_row("us", "AAPL", -0.01)], out_dir=str(tmp_path), now=now
        )

        assert path == os.path.join(str(tmp_path), "2026-12-03.json")
        assert os.listdir(tmp_path) == ["2026-12-03.json"]
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        assert payload["date"] == "2026-12-03"
        assert payload["direction_counts"] == {"us": {"total": 1, "up": 0, "down": 1, "zero": 0}}
        assert payload["biased_markets"] == []
