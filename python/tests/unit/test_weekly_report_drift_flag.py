"""週報の銘柄別の要注意の印を、日次のドリフト検査と同じ物差しで付けるテスト（#3373）。"""

from unittest.mock import patch

import pandas as pd

from src.reporting.drift_thresholds import DriftThresholds

_LOAD = "src.reporting.drift_thresholds.load_drift_thresholds"


def _df(accs, ns, symbols=None) -> pd.DataFrame:
    symbols = symbols or [f"S{i}" for i in range(len(accs))]
    return pd.DataFrame(
        {
            "market": ["us"] * len(accs),
            "symbol": symbols,
            "direction_accuracy": accs,
            "mean_abs_error": [0.01] * len(accs),
            "n_samples": ns,
        }
    )


def _rows(accuracy_df, **kwargs) -> list[str]:
    """send_weekly_report の本文から銘柄の行だけを返す。"""
    from src.reporting.discord.discord_utils import send_weekly_report

    with patch(
        "src.reporting.discord.webhook_sender.send_webhook_text", return_value=True
    ) as mock_send:
        send_weekly_report(
            accuracy_df=accuracy_df,
            diff_summary={"tracked_count": 0},
            snapshots_df=pd.DataFrame(),
            **kwargs,
        )
    text = "\n".join(call.args[0] for call in mock_send.call_args_list)
    return [line for line in text.splitlines() if line.startswith("• `")]


def _flagged(rows: list[str]) -> list[str]:
    return [row.split("`")[1] for row in rows if row.endswith(" ⚠️")]


def test_no_flag_below_min_samples():
    """n_samples が min_samples 未満の銘柄は、正解率が 0.45 以下でも印が付かない"""
    from src.orchestration.jobs.weekly_drift_marks import weekly_drift_marks

    df = _df([0.20, 0.40, 0.80], [3, 5, 4])
    with patch(_LOAD, return_value=DriftThresholds()):
        flagged = weekly_drift_marks(df, None)[0]
    assert flagged == set()
    assert _flagged(_rows(df, drift_flagged=flagged)) == []


def test_no_flag_above_median_adjusted_line():
    """全銘柄の正解率が低く線が中央値-0.20 まで下がるとき、その線より上の銘柄に印が付かない"""
    from src.orchestration.jobs.weekly_drift_marks import weekly_drift_marks

    # 中央値 0.35 → 実効の線 min(0.45, 0.15) = 0.15。0.10 の銘柄だけが線以下
    df = _df([0.10, 0.30, 0.35, 0.40, 0.42], [20] * 5)
    with patch(_LOAD, return_value=DriftThresholds()):
        flagged = weekly_drift_marks(df, None)[0]
    assert flagged == {("us", "S0")}
    assert _flagged(_rows(df, drift_flagged=flagged)) == ["us/S0"]


def test_default_call_keeps_current_text():
    """新しい引数を渡さない呼び方では、今までどおり 0.45 以下の行に印が付く"""
    df = _df([0.20, 0.45, 0.80], [3, 5, 4])
    rows = _rows(df)
    assert [row.endswith(" ⚠️") for row in rows] == [True, True, False]
    assert rows == _rows(df, drift_flagged=None)
    assert rows[0].endswith("正解率=20.0%, 平均誤差=0.0100, N=3 ⚠️")


def test_thresholds_fall_back_to_default_when_unreadable():
    """線を読めないときは既定の線で判定する"""
    from src.orchestration.jobs.weekly_drift_marks import weekly_drift_marks

    df = _df([0.10, 0.30, 0.35, 0.40, 0.42], [20] * 5)
    with patch(_LOAD, side_effect=RuntimeError("db down")):
        assert weekly_drift_marks(df, None)[0] == {("us", "S0")}


def test_none_for_empty_or_non_frame():
    """空の表・表でない値は None（今の印のまま）"""
    from src.orchestration.jobs.weekly_drift_marks import weekly_drift_marks

    assert weekly_drift_marks(pd.DataFrame(), None)[0] is None
    assert weekly_drift_marks(None, None)[0] is None
