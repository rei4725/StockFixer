"""週報の3週連続低下の警告に、予想の向きの片寄りの判定を当てるテスト（#3647）。"""

from unittest.mock import patch

import pandas as pd

_ALERT = "3 週連続で低下しています"


def _snapshots() -> pd.DataFrame:
    """3週が続けて下がり、下げの割合が線（5%）以上の週の記録。"""
    weeks = ["2026-11-30", "2026-11-23", "2026-11-16"]
    accs = [0.40, 0.50, 0.60]
    return pd.DataFrame(
        {
            "week_start": weeks,
            "market": ["us"] * 3,
            "symbol": ["AAA"] * 3,
            "direction_accuracy": accs,
            "n_samples": [20] * 3,
        }
    )


def _text(**kwargs) -> str:
    from src.reporting.discord.discord_utils import send_weekly_report

    accuracy_df = pd.DataFrame(
        {
            "market": ["us"],
            "symbol": ["AAA"],
            "direction_accuracy": [0.5],
            "mean_abs_error": [0.01],
            "n_samples": [20],
        }
    )
    with patch(
        "src.reporting.discord.webhook_sender.send_webhook_text", return_value=True
    ) as mock_send:
        send_weekly_report(
            accuracy_df=accuracy_df,
            diff_summary={"tracked_count": 0},
            snapshots_df=_snapshots(),
            **kwargs,
        )
    return "\n".join(call.args[0] for call in mock_send.call_args_list)


def test_skewed_week_replaces_alert_with_not_judged_line():
    """3週のどれかが片寄りの週なら警告を出さず、判定しない行にその週を書く"""
    text = _text(skewed_weeks=["2026-11-16"])
    assert _ALERT not in text
    assert "判定しない（予想の向きの片寄り: 2026-11-16）" in text


def test_skewed_week_outside_three_weeks_keeps_alert():
    """片寄りの週が警告の3週の外なら、今と同じ警告が出る"""
    text = _text(skewed_weeks=["2026-11-09"])
    assert _ALERT in text
    assert "判定しない" not in text


def test_no_skewed_weeks_keeps_alert():
    """片寄りの週を渡さない・空のときは今と同じ警告が出る"""
    for kwargs in ({}, {"skewed_weeks": []}, {"skewed_weeks": None}):
        text = _text(**kwargs)
        assert _ALERT in text
        assert "判定しない" not in text


def _runs(rows) -> pd.DataFrame:
    """予想の回ごとの上げの数（_load_weekly_up_rates が SQL で読む形）。"""
    return pd.DataFrame(rows, columns=["predicted_at", "pred_up", "act_up", "n"])


def test_entry_uses_drift_monitor_measure():
    """入口は drift_monitor と同じ物差し（週の上げ率の線と日ごとの片寄り）で片寄りの週を求める"""
    from src.orchestration.jobs.weekly_drift_marks import weekly_skewed_weeks

    runs = _runs(
        [
            # 2026-11-16 の週: 週の上げ率 0.99（線の外）
            ("2026-11-17 07:00:00", 99, 50, 100),
            # 2026-11-23 の週: 週の値は 0.5 で線の内だが、3日のうち2日が線の外（日ごとの片寄り）
            ("2026-11-24 07:00:00", 100, 50, 100),
            ("2026-11-25 07:00:00", 0, 50, 100),
            ("2026-11-26 07:00:00", 50, 50, 100),
            # 2026-11-30 の週: 上げ率 0.5 で片寄りなし
            ("2026-12-01 07:00:00", 50, 50, 100),
        ]
    )
    with patch("src.prediction.drift_monitor.pd.read_sql", return_value=runs), patch(
        "src.prediction.drift_monitor._db_connection"
    ):
        skewed = weekly_skewed_weeks(horizon=1)
    assert sorted(skewed) == ["2026-11-16", "2026-11-23"]


def test_entry_returns_empty_on_load_failure():
    """上げ率を読めないときは空を返し、週報は今の警告のまま送る"""
    from src.orchestration.jobs.weekly_drift_marks import weekly_skewed_weeks

    with patch(
        "src.prediction.drift_monitor._load_weekly_up_rates", side_effect=RuntimeError("db")
    ):
        assert weekly_skewed_weeks(horizon=1) == []
