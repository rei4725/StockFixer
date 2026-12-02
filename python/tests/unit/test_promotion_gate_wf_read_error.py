"""昇格ゲートが WF サマリー CSV を読めない週を gate の失敗にできることのテスト（#2448）。"""

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.utils.wf_summary import load_latest_wf_summary


def _write_broken_csv(results_dir: Path) -> None:
    """read_csv が EmptyDataError を出す空の CSV を最新の WF サマリーとして置く。"""
    report_dir = results_dir / "backtest" / "walk_forward_reports"
    report_dir.mkdir(parents=True)
    (report_dir / "wf_summary_20261125_230728.csv").write_text("", encoding="utf-8")


def _gate_patches(stack: ExitStack, results_dir: Path) -> None:
    stack.enter_context(
        patch("src.prediction.promotion_gate.get_results_dir", return_value=str(results_dir))
    )
    stack.enter_context(
        patch(
            "src.prediction.promotion_gate.load_prediction_accuracy",
            return_value=pd.DataFrame(),
        )
    )
    stack.enter_context(patch("src.prediction.promotion_gate._collect_run_ids", return_value=[]))


def test_evaluate_promotion_raises_on_wf_read_error_when_asked(tmp_path):
    """raise_on_error=True なら、WF の CSV の読み込みの例外を基準未達にせず投げる。"""
    from src.prediction.promotion_gate import evaluate_promotion

    _write_broken_csv(tmp_path)
    with ExitStack() as stack:
        _gate_patches(stack, tmp_path)
        with pytest.raises(pd.errors.EmptyDataError):
            evaluate_promotion("challenger", "production", raise_on_error=True)


def test_evaluate_promotion_default_keeps_none_on_wf_read_error(tmp_path):
    """raise_on_error を渡さない呼び出しは、今までどおり WF の値を None にして判定する。"""
    from src.prediction.promotion_gate import evaluate_promotion

    _write_broken_csv(tmp_path)
    with ExitStack() as stack:
        _gate_patches(stack, tmp_path)
        result = evaluate_promotion("challenger", "production")

    assert result.eligible is False
    assert result.criteria["net_return"]["passed"] is False


def test_load_latest_wf_summary_raises_when_asked(tmp_path):
    (tmp_path / "wf_summary_20261125_230728.csv").write_text("", encoding="utf-8")

    with pytest.raises(pd.errors.EmptyDataError):
        load_latest_wf_summary(tmp_path, raise_on_error=True)


def test_load_latest_wf_summary_default_returns_none_on_read_error(tmp_path):
    (tmp_path / "wf_summary_20261125_230728.csv").write_text("", encoding="utf-8")

    assert load_latest_wf_summary(tmp_path) == (None, None)
    assert load_latest_wf_summary(tmp_path, raise_on_error=False) == (None, None)


def test_load_latest_wf_summary_no_csv_returns_none_even_when_strict(tmp_path):
    """CSV が1つも無いときは raise_on_error=True でも今までどおり (None, None)。"""
    assert load_latest_wf_summary(tmp_path, raise_on_error=True) == (None, None)
