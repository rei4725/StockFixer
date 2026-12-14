"""紙の週の成績の投資比率の週の最大 max_exposure のユニットテスト（#3176）"""

import json
from datetime import date

import pandas as pd
import pytest

from src.reporting.paper_weekly_trend import (
    RETURN_METRICS,
    build_paper_weekly_trend,
    format_paper_weekly_markdown,
    load_paper_weekly_trend,
)
from src.trading.paper_equity import compute_weekly_results

_INITIAL = 1_000_000.0
_COLUMNS = ["market", "symbol", "side", "qty", "fill_price", "filled_at"]
# 前週に元手の半分（5,000 株 × 100 円）を買い、残りは現金
_ORDERS = pd.DataFrame(
    [("jp", "7203", 1, 5000, 100.0, pd.Timestamp("2026-10-07"))], columns=_COLUMNS
)


def _price_loader(market, symbol):
    """火曜（2026-10-13）だけ 160 円、ほかの日は 100 円。

    前日比は分割の比の段差の線（0.55〜1.8）の内にし、記録待ちの分割の欠け（#3302）に当てない。
    """
    idx = pd.bdate_range("2026-09-28", "2026-10-16")
    prices = pd.Series(100.0, index=idx)
    prices[pd.Timestamp("2026-10-13")] = 160.0
    return prices


def _fetcher(ticker, start, end):
    return {"ticker": ticker, "total_return": 0.01, "start": start, "end": end}


def test_max_exposure_is_daily_max_and_exposure_stays_mean():
    result = compute_weekly_results(_ORDERS, _price_loader, _INITIAL, date(2026, 10, 17), _fetcher)
    jp = result["markets"]["jp"]
    # 数える日は前週金曜 10-09 と月〜木 10-12〜10-15 の5日。
    # 100 円の日は 500,000 ÷ 1,000,000 = 0.5、160 円の 10-13 は 800,000 ÷ 1,300,000
    assert jp["exposure"] == pytest.approx((0.5 * 4 + 8 / 13) / 5)
    assert jp["max_exposure"] == pytest.approx(8 / 13)
    # 保有の無い市場は平均も最大も 0
    us = result["markets"]["us"]
    assert us["exposure"] == 0.0
    assert us["max_exposure"] == 0.0


def _section(exposure, max_exposure=None, with_max=True):
    section = {
        "weekly_return": 0.01,
        "benchmark_ticker": "1306.T",
        "benchmark_return": 0.02,
        "excess_return": 0.0,
        "excess_return_unscaled": -0.01,
        "exposure": exposure,
        "excess_basis": "exposure_scaled",
        "fills": 1,
        "valued_at_fill_price": [],
        "partial_week": False,
        "missing_week_end_close": [],
    }
    if with_max:
        section["max_exposure"] = max_exposure
    return section


def _write(path, week, start, end, section):
    path.write_text(
        json.dumps({"week": week, "start": start, "end": end, "markets": {"jp": section}}),
        encoding="utf-8",
    )


def test_trend_puts_max_exposure_after_exposure_and_blank_for_old_weeks(tmp_path):
    _write(
        tmp_path / "2026-W45.json",
        "2026-W45",
        "2026-11-02",
        "2026-11-06",
        _section(0.4, None, False),
    )
    _write(tmp_path / "2026-W46.json", "2026-W46", "2026-11-09", "2026-11-13", _section(0.3, 0.45))

    df = load_paper_weekly_trend(str(tmp_path))

    columns = list(df.columns)
    assert columns.index("max_exposure") == columns.index("exposure") + 1
    assert RETURN_METRICS[-1] == "max_exposure"
    old = df[df["week"] == "2026-W45"].iloc[0]
    new = df[df["week"] == "2026-W46"].iloc[0]
    assert pd.isna(old["max_exposure"])
    assert new["max_exposure"] == pytest.approx(0.45)
    # 古い週のほかの列は、鍵の無い表と同じ値のまま
    without = build_paper_weekly_trend(
        [
            {
                "week": "2026-W45",
                "start": "2026-11-02",
                "end": "2026-11-06",
                "markets": {"jp": _section(0.4, None, False)},
            }
        ]
    ).iloc[0]
    for column in df.columns:
        if column == "max_exposure":
            continue
        assert (pd.isna(old[column]) and pd.isna(without[column])) or old[column] == without[
            column
        ], column
    markdown = format_paper_weekly_markdown(df[df["week"] == "2026-W45"])
    header = [c.strip() for c in markdown.splitlines()[0].strip("|").split("|")]
    line = [row for row in markdown.splitlines() if "| jp |" in row][0]
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells[header.index("max_exposure")] == ""
    assert cells[header.index("exposure")] == "0.400000"
