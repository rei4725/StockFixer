"""週次の Discord の文と Claude 講評の入力の paper/real 乖離で、
件数0の窓の補った 0.0 を測った値として出さないことを確かめる（#2798）。
"""

from unittest.mock import patch

import pandas as pd

from src.reporting import llm_review
from src.reporting.discord.notifications_report import send_weekly_report


def _accuracy_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "market": "jp",
                "symbol": "7203",
                "direction_accuracy": 0.55,
                "mean_abs_error": 0.012,
                "n_samples": 20,
            }
        ]
    )


def _diff(**overrides: float) -> dict:
    base = {
        "tracked_count": 3,
        "paper_filled_count": 2,
        "comparable_count": 0,
        "avg_paper_slippage": 0.001,
        "avg_real_slippage": 0.0,
        "avg_abs_price_diff": 0.0,
        "avg_abs_diff_ratio": 0.0,
        "max_abs_price_diff": 0.0,
    }
    base.update(overrides)
    return base


def _sent_text(diff_summary: dict) -> str:
    with patch(
        "src.reporting.discord.notifications_report.send_webhook_text_chunked",
        return_value=True,
    ) as mock_send:
        send_weekly_report(
            accuracy_df=_accuracy_df(),
            horizon=1,
            diff_summary=diff_summary,
            snapshots_df=pd.DataFrame(),
        )
    return str(mock_send.call_args[0][0])


def test_discord_no_comparable_shows_na_for_real_side() -> None:
    text = _sent_text(_diff())
    assert "comparable=0件" in text
    assert "平均real slippage=N/A" in text
    assert "平均価格差=N/A" in text
    assert "平均乖離率=N/A" in text
    assert "最大価格差=N/A" in text
    assert "平均real slippage=0.000%" not in text
    assert "平均乖離率=0.000%" not in text
    assert "平均paper slippage=0.100%" in text


def test_discord_no_paper_fills_shows_na_for_paper_slippage() -> None:
    text = _sent_text(_diff(paper_filled_count=0, avg_paper_slippage=0.0))
    assert "平均paper slippage=N/A" in text
    assert "平均paper slippage=0.000%" not in text


def test_discord_with_counts_keeps_values() -> None:
    text = _sent_text(
        _diff(
            comparable_count=2,
            avg_real_slippage=0.002,
            avg_abs_price_diff=3.5,
            avg_abs_diff_ratio=0.0035,
            max_abs_price_diff=7.0,
        )
    )
    assert "平均paper slippage=0.100%, 平均real slippage=0.200%" in text
    assert "平均価格差=3.500, 平均乖離率=0.350%, 最大価格差=7.000" in text


def test_review_digest_no_comparable_has_no_zero_values() -> None:
    digest = llm_review._build_metrics_digest(_accuracy_df(), _diff(), horizon=1)
    assert "comparable=0件" in digest
    assert "比べられる約定なし" in digest
    assert "平均real slippage=0.000%" not in digest
    assert "平均乖離率=0.000%" not in digest
    assert "平均paper slippage=0.100%" in digest


def test_review_digest_no_paper_fills_has_no_zero_paper_slippage() -> None:
    digest = llm_review._build_metrics_digest(
        _accuracy_df(), _diff(paper_filled_count=0, avg_paper_slippage=0.0), horizon=1
    )
    assert "平均paper slippage=0.000%" not in digest
    assert "約定したペーパーなし" in digest


def test_review_digest_with_counts_keeps_values() -> None:
    digest = llm_review._build_metrics_digest(
        _accuracy_df(),
        _diff(comparable_count=2, avg_real_slippage=0.002, avg_abs_diff_ratio=0.0035),
        horizon=1,
    )
    assert (
        "- tracked=3件, comparable=2件, 平均paper slippage=0.100%, "
        "平均real slippage=0.200%, 平均乖離率=0.350%"
    ) in digest
