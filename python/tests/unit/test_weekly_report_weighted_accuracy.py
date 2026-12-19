"""週報と講評の全体・市場ごとの平均正解率を n_samples で重み付けするテスト（#3638）。"""

from unittest.mock import patch

import pandas as pd

from src.reporting import llm_review
from src.reporting.drift_thresholds import DriftThresholds


def _df(with_n: bool = True) -> pd.DataFrame:
    data = {
        "market": ["jp", "jp", "us"],
        "symbol": ["7203", "6758", "AAPL"],
        "direction_accuracy": [0.6, 0.0, 0.6],
        "mean_abs_error": [0.01, 0.01, 0.01],
    }
    if with_n:
        data["n_samples"] = [5, 1, 5]
    return pd.DataFrame(data)


def _send(accuracy_df) -> list[str]:
    from src.reporting.discord.discord_utils import send_weekly_report

    with patch(
        "src.reporting.discord.webhook_sender.send_webhook_text", return_value=True
    ) as mock_send:
        send_weekly_report(
            accuracy_df=accuracy_df,
            diff_summary={"tracked_count": 0},
            snapshots_df=pd.DataFrame(),
        )
    return "\n".join(call.args[0] for call in mock_send.call_args_list).splitlines()


def _digest(df) -> str:
    with patch(
        "src.reporting.drift_thresholds.load_drift_thresholds", return_value=DriftThresholds()
    ):
        return llm_review._build_metrics_digest(df, None, 1)


def test_weekly_report_overall_and_market_lines_are_weighted():
    """5件で 0.6 と1件で 0.0 の jp は 50.0%、全体は (3+0+3)/11"""
    jp_only = _df()[lambda d: d["market"] == "jp"]
    lines = _send(jp_only)
    assert "**全体平均正解率**: 50.0% (2銘柄)" in lines
    assert "• jp: 平均正解率 50.0%（2 銘柄）" in lines

    lines = _send(_df())
    assert "**全体平均正解率**: 54.5% (3銘柄)" in lines
    assert "• jp: 平均正解率 50.0%（2 銘柄）" in lines
    assert "• us: 平均正解率 60.0%（1 銘柄）" in lines


def test_llm_digest_overall_line_is_weighted():
    jp_only = _df()[lambda d: d["market"] == "jp"]
    assert "全体平均方向正解率: 50.0%（2銘柄）" in _digest(jp_only).splitlines()


def test_without_n_samples_falls_back_to_simple_mean():
    """n_samples の列が無い表は銘柄ごとの単純平均のまま"""
    jp_only = _df(with_n=False)[lambda d: d["market"] == "jp"]
    lines = _send(jp_only)
    assert "**全体平均正解率**: 30.0% (2銘柄)" in lines
    assert "• jp: 平均正解率 30.0%（2 銘柄）" in lines
    assert "全体平均方向正解率: 30.0%（2銘柄）" in _digest(jp_only).splitlines()


def test_weighted_accuracy_mean_helper():
    """件数の重み・列が無い・全部欠け・合計0の扱い"""
    from src.reporting.accuracy_mean import weighted_accuracy_mean

    jp = _df()[lambda d: d["market"] == "jp"]
    assert weighted_accuracy_mean(jp) == 0.5
    assert weighted_accuracy_mean(_df(with_n=False)[lambda d: d["market"] == "jp"]) == 0.3
    assert weighted_accuracy_mean(jp.assign(n_samples=[None, None])) == 0.3
    assert weighted_accuracy_mean(jp.assign(n_samples=[0, 0])) == 0.3
    # 欠けた行は重みから外し、残りの行で重み付けする
    assert weighted_accuracy_mean(jp.assign(n_samples=[5, None])) == 0.6
