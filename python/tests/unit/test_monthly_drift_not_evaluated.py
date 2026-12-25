"""月報のドリフト状況の節で、判定0銘柄の月を「判定していない」と書き分けるテスト（#3420）。"""

from datetime import datetime, timezone

import pandas as pd

from src.reporting.kpi import _compute_drift_not_evaluated, get_monthly_kpis
from src.reporting.monthly_drift import drift_section_lines
from src.reporting.monthly_report_trend import parse_monthly_report

_TITLE = "# StockFixer 月次レポート 2026-12"
_SINCE = datetime(2026, 12, 7, 16, 0, 3, tzinfo=timezone.utc)


def _row(symbol: str, n_samples: int) -> dict:
    return {
        "market": "jp",
        "symbol": symbol,
        "mean_abs_error": 0.05,
        "direction_accuracy": 0.5,
        "n_samples": n_samples,
    }


def _few_df() -> pd.DataFrame:
    return pd.DataFrame([_row(f"J{i}", 3) for i in range(4)])


def _kpi(drift_df: pd.DataFrame):
    return get_monthly_kpis(diff_summary=None, accuracy_df=pd.DataFrame(), drift_df=drift_df)


def _section(drift_df: pd.DataFrame, since):
    kpi = _kpi(drift_df)
    return drift_section_lines(kpi.drift_count, kpi.drift_breakdown, kpi.drift_not_evaluated, since)


def test_no_rows_after_boundary_says_not_evaluated():
    """境の後に採点の行が無い月は、理由・境の時刻・下限に届かない銘柄数を出し、超過は N/A。"""
    lines = _section(pd.DataFrame(), _SINCE)

    assert lines == [
        "## ドリフト状況（銘柄ごとの直近30件の採点）",
        "",
        "判定していない: 0銘柄（版の境 2026-12-07T16:00:03+00:00 の後の採点の行が無い。"
        "最小サンプル数 10 に届かない 0 銘柄）",
        "",
        "閾値超過銘柄数: N/A",
        "",
    ]


def test_all_below_min_samples_says_not_evaluated():
    """全銘柄が最小サンプル数に届かない月は、週報と同じ語で1行出し、超過は N/A。"""
    lines = _section(_few_df(), _SINCE)

    assert (
        "判定していない: 0銘柄（版の境 2026-12-07T16:00:03+00:00 の後の採点が"
        "最小サンプル数 10 に届かない 4 銘柄）"
    ) in lines
    assert not any(line.startswith("判定した銘柄数") for line in lines)
    assert lines[-2:] == ["閾値超過銘柄数: N/A", ""]


def test_unknown_boundary_says_unknown():
    """境が None なら「境不明」と書く。"""
    lines = _section(_few_df(), None)
    assert "判定していない: 0銘柄（境不明。採点が最小サンプル数 10 に届かない 4 銘柄）" in lines
    lines = _section(pd.DataFrame(), None)
    assert (
        "判定していない: 0銘柄（境不明。採点の行が無い。最小サンプル数 10 に届かない 0 銘柄）"
        in lines
    )


def test_stale_only_says_no_current_symbols():
    """最後の予想が古い銘柄を外して何も残らない月も、判定していないと書く。"""
    df = _few_df().assign(n_samples=30, last_predicted_at="20200101_000000")
    reason = _compute_drift_not_evaluated(df)
    assert reason is not None and reason.reason == "no_current_symbols"
    lines = drift_section_lines(0, None, reason, _SINCE)
    assert lines[-2:] == ["閾値超過銘柄数: N/A", ""]
    assert lines[2].startswith("判定していない: 0銘柄（版の境 2026-12-07T16:00:03+00:00 の後の")


def test_evaluated_month_has_no_reason():
    """1銘柄以上を判定した月は理由を持たず、節は今と同じ。"""
    df = pd.concat([_few_df(), pd.DataFrame([_row("JOK", 30)])], ignore_index=True)
    kpi = _kpi(df)
    assert kpi.drift_not_evaluated is None
    assert drift_section_lines(
        kpi.drift_count, kpi.drift_breakdown, kpi.drift_not_evaluated, _SINCE
    ) == drift_section_lines(kpi.drift_count, kpi.drift_breakdown)


def test_trend_reads_not_evaluated_month_as_blank():
    """流れの表は、判定していない月の drift_symbol_count を空にする。"""
    text = "\n".join([_TITLE, "", *_section(_few_df(), _SINCE)])
    row = parse_monthly_report(text, "2026-12")
    assert row is not None
    assert row["drift_symbol_count"] == ""
