"""週次学習の後のドリフト警告を、日次の検査と同じ物差しで絞るテスト（#3356）。"""

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd

from src.reporting.drift_thresholds import DriftThresholds, select_drifted_symbols

_THRESHOLDS = DriftThresholds(min_samples=10)


def _recent_stamp() -> str:
    now = datetime.now(timezone.utc) - timedelta(hours=1)
    return now.strftime("%Y%m%d_%H%M%S")


def _summary(rows: list[tuple[str, float, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["us"] * len(rows),
            "symbol": [r[0] for r in rows],
            "direction_accuracy": [r[1] for r in rows],
            "mean_abs_error": [r[2] for r in rows],
            "n_samples": [r[3] for r in rows],
            "last_predicted_at": [_recent_stamp()] * len(rows),
        }
    )


def _run(summary: pd.DataFrame):
    from src.orchestration.jobs.weekly_drift_alert import send_weekly_drift_alert

    with (
        patch(
            "src.orchestration.jobs.weekly_drift_alert.load_drift_thresholds",
            return_value=_THRESHOLDS,
        ),
        patch(
            "src.reporting.discord.notifications_drift.send_webhook_text", return_value=True
        ) as mock_send,
        patch("src.reporting.discord.notifications_drift.symbol_name_suffix", return_value=""),
    ):
        result = send_weekly_drift_alert(summary)
    return result, mock_send


def test_symbol_below_min_samples_is_not_listed():
    """n_samples が min_samples 未満の銘柄は、正解率 0.45 以下でも載らない。"""
    rows = [(f"OK{i}", 0.55, 0.010, 20) for i in range(9)]
    rows.append(("FEW", 0.20, 0.010, 5))
    rows.append(("BAD", 0.10, 0.010, 20))
    result, mock_send = _run(_summary(rows))

    assert result is True
    mock_send.assert_called_once()
    text = mock_send.call_args[0][0]
    assert "us/BAD" in text
    assert "us/FEW" not in text


def test_all_below_min_samples_does_not_call_webhook():
    """全銘柄が min_samples 未満の表では webhook を呼ばない。"""
    rows = [("A", 0.20, 0.010, 5), ("B", 0.40, 0.010, 3), ("C", 0.0, 0.050, 2)]
    result, mock_send = _run(_summary(rows))

    assert result is False
    mock_send.assert_not_called()


def test_listed_symbols_match_select_drifted_symbols_triggered():
    """警告に載る銘柄が select_drifted_symbols の triggered と一致する。"""
    rows = [(f"OK{i}", 0.60, 0.010, 20) for i in range(8)]
    rows += [
        ("LOWHIT", 0.30, 0.010, 20),  # Hit Rate の線を下回る
        ("HIGHMAE", 0.60, 0.090, 20),  # MAE の線を超える（正解率は高い）
        ("FEW", 0.10, 0.090, 4),  # 最小サンプル数未満
        ("EDGE", 0.42, 0.010, 20),  # 固定の 0.45 以下だが中央値-0.20 の線より上
    ]
    summary = _summary(rows)
    expected = set(select_drifted_symbols(summary, _THRESHOLDS).triggered["symbol"])
    result, mock_send = _run(summary)

    assert result is True
    text = mock_send.call_args[0][0]
    listed = {s for s in summary["symbol"] if f"`us/{s}`" in text}
    assert listed == expected
    assert expected == {"LOWHIT", "HIGHMAE"}


def test_stale_symbol_is_dropped():
    """予想が止まった銘柄（最後の予想が古い）は、日次と同じく外す。"""
    rows = [(f"OK{i}", 0.60, 0.010, 20) for i in range(9)]
    rows.append(("STALE", 0.10, 0.010, 20))
    summary = _summary(rows)
    summary.loc[summary["symbol"] == "STALE", "last_predicted_at"] = "20200101_000000"
    result, mock_send = _run(summary)

    assert result is False
    mock_send.assert_not_called()


def test_non_dataframe_summary_is_skipped():
    """表でない戻り（None）では送らない。"""
    result, mock_send = _run(None)  # type: ignore[arg-type]

    assert result is False
    mock_send.assert_not_called()
