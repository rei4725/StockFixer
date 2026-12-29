"""週の Walk-Forward レポートにバックテストのコードの版を残す（#3922）

W52 はバックテストの約定の動きを直した後の回で、全体平均の total_return が -0.35 から -0.58 に
下がったが、md はその段差を銘柄ごとの悪化として並べ、版が変わったことを書かなかった。
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.backtest.walk_forward_code_version import backtest_code_version
from src.backtest.walk_forward_report import run_walk_forward_comparison_report
from src.domain.types import SymbolTask

_MOD = "src.backtest.walk_forward_report"
_SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]
_V1 = "111111111111"
_V2 = "222222222222"
_PREV = "wf_summary_20261105_010000.csv"


class _Killed(BaseException):
    """デプロイの起き直しでプロセスが消えたことの代わり"""


def _run(report_dir: Path, version: str, kill_at: str | None = None, fail: str = "") -> dict:
    def _fake_wf(**kwargs):
        symbol = kwargs["symbol"]
        if symbol == kill_at:
            raise _Killed()
        if symbol == fail:
            raise ValueError("no data")
        return None, None, pd.DataFrame({"total_return": [0.01, 0.03]})

    result: dict = {}
    with (
        patch(f"{_MOD}.run_backtest_walk_forward", side_effect=_fake_wf),
        patch(f"{_MOD}.get_results_dir", return_value=str(report_dir.parent)),
        patch(f"{_MOD}.ensure_dir", return_value=str(report_dir)),
        patch(f"{_MOD}.save_experiment_run"),
        patch(f"{_MOD}.week_key_at", return_value="2026-W53"),
        patch(f"{_MOD}.backtest_code_version", return_value=version),
    ):
        try:
            result = run_walk_forward_comparison_report(
                [SymbolTask(market="us", symbol=s) for s in _SYMBOLS]
            )
        except _Killed:
            pass
    return result


def _header(result: dict) -> str:
    """md の最初の見出し（##）より前の頭の部分"""
    markdown = Path(result["markdown_path"]).read_text(encoding="utf-8")
    return markdown.split("\n## ")[0]


def _write_prev(report_dir: Path, versions: list[str] | None) -> None:
    data: dict = {"total_return": [0.01] * 4, "market": ["us"] * 4, "symbol": _SYMBOLS}
    if versions is not None:
        data["code_version"] = versions
    pd.DataFrame(data).to_csv(report_dir / _PREV, index=False)


@pytest.fixture
def report_dir(tmp_path: Path) -> Path:
    path = tmp_path / "walk_forward_reports"
    path.mkdir()
    return path


def test_all_rows_result_and_markdown_head_carry_the_version(report_dir):
    result = _run(report_dir, _V1, fail="CCC")

    summary = pd.read_csv(result["summary_path"], dtype={"code_version": str})
    # 失敗の行も含め、1回の回の全ての行に同じ版
    assert summary["code_version"].tolist() == [_V1] * 4
    assert result["code_version"] == _V1
    assert result["code_version_counts"] == {_V1: 4}
    header = _header(result)
    assert f"- code_version: {_V1}" in header
    # 版が1つなら混ざりの行は出さない
    assert "混ざっている" not in header


def test_markdown_says_version_differs_from_previous(report_dir):
    _write_prev(report_dir, [_V1] * 4)

    result = _run(report_dir, _V2)

    assert Path(result["previous_path"]).name == _PREV
    assert f"- 前回と版が違う（前回 {_V1} → 今回 {_V2}）" in _header(result)


def test_markdown_says_previous_has_no_version_column(report_dir):
    # 今の全ての wf_summary には版の列が無い。W53 の回はこれを前回として読む
    _write_prev(report_dir, None)

    result = _run(report_dir, _V2)

    header = _header(result)
    assert "前回の wf_summary にバックテストのコードの版の記録が無い" in header
    assert "前回と版が違う" not in header


def test_markdown_has_no_version_line_when_previous_is_same(report_dir):
    _write_prev(report_dir, [_V1] * 4)

    result = _run(report_dir, _V1)

    header = _header(result)
    assert "前回と版が違う" not in header
    assert "記録が無い" not in header


def test_resumed_run_across_versions_shows_counts_per_version(report_dir):
    _run(report_dir, _V1, kill_at="CCC")

    result = _run(report_dir, _V2)

    summary = pd.read_csv(result["summary_path"], dtype={"code_version": str})
    assert summary["symbol"].tolist() == _SYMBOLS
    assert summary["code_version"].tolist() == [_V1, _V1, _V2, _V2]
    assert result["resumed"] == 2
    assert result["code_version"] == _V2
    assert result["code_version_counts"] == {_V1: 2, _V2: 2}
    header = _header(result)
    assert "版の違う行が混ざっている" in header
    assert f"  - {_V1}: 2" in header
    assert f"  - {_V2}: 2" in header


def test_backtest_code_version_is_stable_twelve_hex_digits():
    version = backtest_code_version()
    assert version == backtest_code_version()
    assert len(version) == 12
    int(version, 16)
