"""月次レポートの「紙の往復（道別）」の節のテスト（#3012）"""

from __future__ import annotations

from typing import Optional
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_paper_roundtrips import paper_roundtrip_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 紙の往復（道別）"
_HORIZON_SECTION = "## ホライズン決済"
_HEADER = (
    "| 市場 | 入った道 | 往復 | 勝ち | 勝率 | 損益 | PF | 勝ち平均 | 負け平均 "
    "| 同じ道で出た | 違う道で出た |"
)
_SEPARATOR = "|---|---|---|---|---|---|---|---|---|---|---|"
_NO_DATA = "紙の往復データなし"
_FAILED = "紙の往復を読めなかった"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}
_COLUMNS = [
    "order_id",
    "market",
    "symbol",
    "side",
    "qty",
    "fill_price",
    "created_at",
    "filled_at",
    "realized_pnl",
]


def _order(oid: str, market: str, symbol: str, side: int, qty: int, price: float, at: str) -> list:
    ts = pd.Timestamp(at)
    return [oid, market, symbol, side, qty, price, ts, ts, None if side == 1 else 1.0]


def _orders(*rows: list) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=_COLUMNS)


def _mixed_orders() -> pd.DataFrame:
    # jp: 予想の道（23 時台 UTC）で入り、ルールの道（7 時台 UTC）で勝って出る
    # us: 予想の道で入り、予想の道で負けて出る
    return _orders(
        _order("1", "jp", "7203", 1, 100, 1000.0, "2026-11-02 23:00"),
        _order("2", "us", "AAPL", 1, 10, 100.0, "2026-11-03 23:00"),
        _order("3", "jp", "7203", 2, 100, 1100.0, "2026-11-10 07:00"),
        _order("4", "us", "AAPL", 2, 10, 90.0, "2026-11-12 23:00"),
    )


def _no_split(failed: list[str]) -> Optional[object]:
    return None


def test_lines_split_markets_into_rows():
    lines = paper_roundtrip_lines("2026-11", _mixed_orders, _no_split)

    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| jp | prediction | 1 | 1 | 100.0% | 10,000 | - | +10.00% | - | 0 | 1 |",
        "| us | prediction | 1 | 0 | 0.0% | -100.00 | 0.00 | - | -10.00% | 1 | 0 |",
        "",
        "分割の記録が取れず直さなかった銘柄: 0 件",
        "",
    ]


def test_lines_exclude_trips_exited_before_month():
    orders = _orders(
        # 10 月に出た往復は数えない
        _order("1", "jp", "7203", 1, 100, 1000.0, "2026-10-01 07:00"),
        _order("2", "jp", "7203", 2, 100, 500.0, "2026-10-20 07:00"),
        _order("3", "jp", "7203", 1, 100, 1000.0, "2026-11-02 07:00"),
        _order("4", "jp", "7203", 2, 100, 1200.0, "2026-11-10 07:00"),
    )

    lines = paper_roundtrip_lines("2026-11", lambda: orders, _no_split)

    assert lines[4] == "| jp | rule | 1 | 1 | 100.0% | 20,000 | - | +20.00% | - | 1 | 0 |"
    assert len([line for line in lines if line.startswith("| jp ")]) == 1


def test_lines_pf_dash_when_no_loss():
    orders = _orders(
        _order("1", "jp", "7203", 1, 100, 1000.0, "2026-11-02 07:00"),
        _order("2", "jp", "7203", 2, 50, 1000.0, "2026-11-05 07:00"),
        _order("3", "jp", "7203", 2, 50, 1100.0, "2026-11-06 07:00"),
    )

    lines = paper_roundtrip_lines("2026-11", lambda: orders, _no_split)

    # 損益 0 の往復は負けに入れないので、総損失は 0 で PF は -
    assert lines[4] == "| jp | rule | 2 | 1 | 50.0% | 5,000 | - | +10.00% | - | 2 | 0 |"


def test_lines_count_unadjusted_symbols():
    def factory(failed: list[str]):
        def load(market: str, symbol: str):
            failed.append(symbol)
            return None

        return load

    lines = paper_roundtrip_lines("2026-11", _mixed_orders, factory)

    # 取れない銘柄の往復は道別の行から外すので、行が無くなる
    assert lines[2] == "対象の月に出た紙の往復なし"
    assert lines[-2] == (
        "分割の記録が取れず直さなかった銘柄: 2 件（7203, AAPL）。道別の数字から外した往復: 2 件"
    )


def test_lines_drop_trips_of_unadjusted_symbol():
    # 7203 は分割の記録が取れず、分割の前の 100 株 1,000 円の買いに、分割の後に紙のブローカーが
    # 直した 200 株 500 円の売りが当たって幻の負けになる。6758 は記録が取れて勝つ
    orders = _orders(
        _order("1", "jp", "7203", 1, 100, 1000.0, "2026-11-02 07:00"),
        _order("2", "jp", "6758", 1, 100, 1000.0, "2026-11-02 07:00"),
        _order("3", "jp", "7203", 2, 200, 500.0, "2026-11-10 07:00"),
        _order("4", "jp", "6758", 2, 100, 1100.0, "2026-11-10 07:00"),
    )

    def factory(failed: list[str]):
        def load(market: str, symbol: str):
            if symbol == "7203":
                failed.append(symbol)
            return None

        return load

    lines = paper_roundtrip_lines("2026-11", lambda: orders, factory)

    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| jp | rule | 1 | 1 | 100.0% | 10,000 | - | +10.00% | - | 1 | 0 |",
        "",
        "分割の記録が取れず直さなかった銘柄: 1 件（7203）。道別の数字から外した往復: 1 件",
        "",
    ]


def test_lines_no_trips_in_month():
    lines = paper_roundtrip_lines("2026-09", _mixed_orders, _no_split)

    assert lines == [
        _SECTION,
        "",
        "対象の月に出た紙の往復なし",
        "",
        "分割の記録が取れず直さなかった銘柄: 0 件",
        "",
    ]


def test_lines_no_data_without_loader():
    assert paper_roundtrip_lines("2026-11", None, None) == [_SECTION, "", _NO_DATA, ""]


def test_lines_failed_when_loader_raises():
    def broken() -> pd.DataFrame:
        raise RuntimeError("db down")

    with patch("src.reporting.monthly_paper_roundtrips.logger") as logger:
        lines = paper_roundtrip_lines("2026-11", broken, _no_split)

    assert lines == [_SECTION, "", _FAILED, ""]
    logger.error.assert_called_once()


def _report(tmp_path, **kwargs) -> str:
    with (
        patch("src.reporting.monthly._load_latest_wf_summary", return_value=(pd.DataFrame(), None)),
        patch(
            "src.reporting.monthly.get_monthly_kpis",
            return_value=MonthlyKPI(
                hit_rate=0.55,
                avg_slippage=0.001,
                drift_count=3,
                diff_summary=_DIFF_SUMMARY,
            ),
        ),
        patch("src.reporting.monthly.get_results_dir", return_value=str(tmp_path)),
    ):
        analytics = InMemoryAnalyticsQuery()
        summary = run_monthly_report(target_month="2026-11", analytics=analytics)
        path = save_monthly_report_to_file(summary, analytics=analytics, **kwargs)
    return open(path, encoding="utf-8").read()


def test_report_appends_section_after_horizon_exit(tmp_path):
    text = _report(
        tmp_path, roundtrip_orders_loader=_mixed_orders, roundtrip_split_loader=_no_split
    )
    lines = text.splitlines()

    assert text.index(_HORIZON_SECTION) < text.index(_SECTION)
    start = lines.index(_SECTION)
    assert (
        "| jp | prediction | 1 | 1 | 100.0% | 10,000 | - | +10.00% | - | 0 | 1 |" in lines[start:]
    )


def _section_lines(lines: list[str], start: int) -> list[str]:
    """start の見出しから次の `## ` の見出しの前までの空でない行。"""
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return [line for line in lines[start:end] if line.strip()]


def test_report_without_loader_says_no_data(tmp_path):
    lines = _report(tmp_path).splitlines()

    start = lines.index(_SECTION)
    assert _section_lines(lines, start) == [_SECTION, _NO_DATA]


def test_report_saved_when_loader_raises(tmp_path):
    def broken() -> pd.DataFrame:
        raise RuntimeError("db down")

    lines = _report(
        tmp_path, roundtrip_orders_loader=broken, roundtrip_split_loader=_no_split
    ).splitlines()

    start = lines.index(_SECTION)
    assert _section_lines(lines, start) == [_SECTION, _FAILED]


def test_report_trend_ignores_new_section(tmp_path):
    text = _report(
        tmp_path, roundtrip_orders_loader=_mixed_orders, roundtrip_split_loader=_no_split
    )
    without = _report(tmp_path / "empty")

    assert _SECTION in text
    row = parse_monthly_report(text, "2026-11")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-11")
    assert parse_monthly_market_rows(text, "2026-11") == parse_monthly_market_rows(
        without, "2026-11"
    )
