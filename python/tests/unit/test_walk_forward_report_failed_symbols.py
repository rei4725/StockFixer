"""週の Walk-Forward レポートに、引き継いだ銘柄数と失敗した銘柄の名前を出す（#2495）

2026-W49 は消えた回から 487 銘柄を引き継いで終わり、失敗の us/VYLR は CSV とログにしか
無かった。戻り値・md・完了の知らせから読めるようにする。数と CSV の列は変えない。
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.backtest.walk_forward_report import (
    _to_markdown_summary,
    run_walk_forward_comparison_report,
)
from src.domain.types import SymbolTask
from src.reporting.discord.notifications_report import send_walk_forward_report_completion

_MOD = "src.backtest.walk_forward_report"
_NOTIFY = "src.reporting.discord.notifications_report"


def _run(report_dir: Path, symbols: list[str], fail: dict[str, str]) -> dict:
    def _fake_wf(**kwargs):
        symbol = kwargs["symbol"]
        if symbol in fail:
            raise RuntimeError(fail[symbol])
        return None, None, pd.DataFrame({"total_return": [0.01], "sharpe_ratio": [1.0]})

    with (
        patch(f"{_MOD}.run_backtest_walk_forward", side_effect=_fake_wf),
        patch(f"{_MOD}.get_results_dir", return_value=str(report_dir.parent)),
        patch(f"{_MOD}.ensure_dir", return_value=str(report_dir)),
        patch(f"{_MOD}.save_experiment_run"),
        patch(f"{_MOD}.week_key_at", return_value="2026-W49"),
    ):
        return run_walk_forward_comparison_report(
            [SymbolTask(market="us", symbol=s) for s in symbols]
        )


@pytest.fixture
def report_dir(tmp_path: Path) -> Path:
    path = tmp_path / "walk_forward_reports"
    path.mkdir()
    return path


def test_failed_symbols_in_result_and_markdown(report_dir):
    result = _run(report_dir, ["AAA", "VYLR", "CCC"], {"VYLR": "no data"})

    assert result["failed_symbols"] == ["us/VYLR: no data"]
    assert result["resumed"] == 0
    # 数は今までどおり
    assert (result["success"], result["failed"], result["total"]) == (2, 1, 3)
    markdown = Path(result["markdown_path"]).read_text(encoding="utf-8")
    assert "## 失敗した銘柄" in markdown
    assert "- us/VYLR: no data" in markdown
    # CSV の列は変えない
    summary = pd.read_csv(result["summary_path"])
    assert summary.columns.tolist() == [
        "total_return",
        "sharpe_ratio",
        "market",
        "symbol",
        "fold_count",
        "code_version",
        "error",
    ]


def test_experiment_save_failure_keeps_success_row_only(report_dir):
    """実験の記録だけが落ちても、成績の行は成功のまま1行で、失敗に数えない（#2611）"""
    with (
        patch(
            f"{_MOD}.run_backtest_walk_forward",
            return_value=(None, None, pd.DataFrame({"total_return": [0.01]})),
        ),
        patch(f"{_MOD}.get_results_dir", return_value=str(report_dir.parent)),
        patch(f"{_MOD}.ensure_dir", return_value=str(report_dir)),
        patch(f"{_MOD}.save_experiment_run", side_effect=RuntimeError("db down")),
        patch(f"{_MOD}.week_key_at", return_value="2026-W49"),
    ):
        result = run_walk_forward_comparison_report([SymbolTask(market="us", symbol="AAA")])

    summary = pd.read_csv(result["summary_path"])
    assert summary["symbol"].tolist() == ["AAA"]
    assert summary["total_return"].tolist() == [0.01]
    assert "error" not in summary.columns or summary["error"].isna().all()
    assert (result["success"], result["failed"], result["total"]) == (1, 0, 1)
    assert result["failed_symbols"] == []


def test_no_failure_section_without_failures(report_dir):
    result = _run(report_dir, ["AAA", "BBB"], {})

    assert result["failed_symbols"] == []
    markdown = Path(result["markdown_path"]).read_text(encoding="utf-8")
    assert "失敗した銘柄" not in markdown


def test_many_failures_are_cut_to_head_and_rest_count(report_dir):
    symbols = [f"S{i:02d}" for i in range(12)]
    result = _run(report_dir, symbols, {s: "boom" for s in symbols})

    assert result["failed"] == 12
    # 先頭5件と残りの件数
    assert result["failed_symbols"] == [f"us/S{i:02d}: boom" for i in range(5)] + ["ほか 7 件"]


def test_markdown_without_failed_symbols_argument_has_no_section():
    df = pd.DataFrame({"market": ["us"], "symbol": ["AAA"], "total_return": [0.01]})
    assert "失敗した銘柄" not in _to_markdown_summary(df, None)


def _sent_fields(result: dict) -> dict[str, str]:
    with (
        patch(f"{_NOTIFY}.send_status_fields", return_value=True) as sender,
        patch(f"{_NOTIFY}.send_text_file_chunked", return_value=True),
    ):
        send_walk_forward_report_completion(result)
    fields = sender.call_args.args[1]
    return {f["name"]: f["value"] for f in fields}


def test_notification_shows_resumed_and_failed_symbols():
    fields = _sent_fields(
        {
            "success": 783,
            "failed": 1,
            "total": 784,
            "previous_path": None,
            "resumed": 487,
            "failed_symbols": ["us/VYLR: no data"],
        }
    )

    assert fields["♻️ 前の回から引き継いだ"] == "487 銘柄"
    assert fields["❌ 失敗した銘柄"] == "us/VYLR: no data"


def test_notification_omits_new_fields_when_nothing_to_show():
    fields = _sent_fields(
        {
            "success": 3,
            "failed": 0,
            "total": 3,
            "previous_path": None,
            "resumed": 0,
            "failed_symbols": [],
        }
    )

    assert list(fields) == ["🕐 時刻", "✅ 成功", "❌ 失敗", "📊 合計", "📄 前回比較"]


def test_notification_old_dict_keeps_current_fields():
    fields = _sent_fields({"success": 5, "failed": 1, "total": 6, "previous_path": None})

    assert list(fields) == ["🕐 時刻", "✅ 成功", "❌ 失敗", "📊 合計", "📄 前回比較"]


def test_failed_symbols_field_fits_discord_limit():
    long_lines = [f"us/S{i:02d}: " + "x" * 400 for i in range(5)] + ["ほか 7 件"]
    fields = _sent_fields(
        {
            "success": 0,
            "failed": 12,
            "total": 12,
            "previous_path": None,
            "failed_symbols": long_lines,
        }
    )

    assert len(fields["❌ 失敗した銘柄"]) <= 1024
