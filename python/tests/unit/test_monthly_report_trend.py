"""monthly_report_trend（月次レポートの流れの表）のテスト（#2025）。"""

import pandas as pd

from src.reporting.monthly_report_trend import (
    MARKET_TREND_COLUMNS,
    TREND_COLUMNS,
    build_monthly_market_trend,
    build_monthly_report_trend,
    format_monthly_trend_markdown,
    load_monthly_market_trend,
    load_monthly_report_trend,
    load_monthly_reports,
    parse_monthly_market_rows,
    parse_monthly_report,
)

# 5月の形: 週次スナップショットなし、Slippage の説明の行なし
MAY_REPORT = "\n".join(
    [
        "# StockFixer 月次レポート 2026-05",
        "",
        "生成日時: 2026-06-01T00:00:00+00:00",
        "",
        "## KPI サマリー",
        "",
        "| 指標 | 値 |",
        "|---|---|",
        "| Net Return | 3.10% |",
        "| Max Drawdown | -4.20% |",
        "| Sharpe Ratio | 1.05 |",
        "| Hit Rate | 55.00% |",
        "| Avg Slippage | 0.05% |",
        "| 集計銘柄数 | 120 |",
        "| WF スナップショット | N/A |",
        "",
        "## 週次 Hit Rate トレンド",
        "",
        "週次スナップショットデータなし（2 週分以上必要）",
        "",
        "## paper/real 乖離（直近30日）",
        "",
        "| 指標 | 値 |",
        "|---|---|",
        "| 追跡件数 | 0 |",
        "| 比較可能件数 | 0 |",
        "| 平均price乖離 | N/A |",
        "| 平均乖離率 | N/A |",
        "| Paper Slippage | N/A |",
        "| Real Slippage | N/A |",
        "",
        "## ドリフト状況（直近30日）",
        "",
        "閾値超過銘柄数: 703",
        "",
    ]
)

# 10月の形: 週次の表あり、Slippage の説明の行あり、乖離は N/A
OCT_REPORT = "\n".join(
    [
        "# StockFixer 月次レポート 2026-10",
        "",
        "生成日時: 2026-11-01T00:00:00+00:00",
        "",
        "## KPI サマリー",
        "",
        "| 指標 | 値 |",
        "|---|---|",
        "| Net Return | -22.15% |",
        "| Max Drawdown | -25.00% |",
        "| Sharpe Ratio | -2.08 |",
        "| Hit Rate | 48.00% |",
        "| Avg Slippage | 0.10% |",
        "| 集計銘柄数 | 98 |",
        "| WF スナップショット | wf_20261031.json |",
        "",
        "## 市場ごとの基準の物差し",
        "",
        "| 指標 | 値 |",
        "|---|---|",
        "| Hit Rate | 99.00% |",
        "",
        "## 週次 Hit Rate トレンド",
        "",
        "| 項目 | 値 |",
        "|---|---|",
        "| 当週 | 2026-W44 |",
        "| 当週 Hit Rate | 45.00% |",
        "| 過去 4 週平均 Hit Rate | 52.00% |",
        "| 低下率 | 13.46% |",
        "| ドリフト検知 | **YES ⚠️** |",
        "| アラート閾値 | 10.00% |",
        "",
        "## paper/real 乖離（直近30日）",
        "",
        "| 指標 | 値 |",
        "|---|---|",
        "| 追跡件数 | 9 |",
        "| 比較可能件数 | 0 |",
        "| 平均price乖離 | N/A |",
        "| 平均乖離率 | N/A |",
        "| Paper Slippage | 0.12% |",
        "| Real Slippage | N/A |",
        "",
        "Slippage は損の向きを正にした値（買いは高く、売りは安く約定するほど正）。",
        "",
        "## ドリフト状況（直近30日）",
        "",
        "閾値超過銘柄数: 10",
        "",
    ]
)


def test_parse_may_form_blanks_na_and_missing_weekly():
    row = parse_monthly_report(MAY_REPORT, "2026-05")
    assert row is not None
    assert row["month"] == "2026-05"
    assert row["net_return"] == "3.10%"
    assert row["sharpe_ratio"] == "1.05"
    assert row["symbol_count"] == "120"
    assert row["wf_snapshot"] == ""
    assert row["week_hit_rate"] == ""
    assert row["past_avg_hit_rate"] == ""
    assert row["drift_detected"] == ""
    assert row["tracked_count"] == "0"
    assert row["paper_slippage"] == ""
    assert row["drift_symbol_count"] == "703"


def test_parse_oct_form_reads_weekly_and_ignores_baseline_section():
    row = parse_monthly_report(OCT_REPORT, "2026-10")
    assert row is not None
    assert row["net_return"] == "-22.15%"
    assert row["max_drawdown"] == "-25.00%"
    assert row["sharpe_ratio"] == "-2.08"
    # 基準の物差しの節の Hit Rate で KPI の Hit Rate を上書きしない
    assert row["hit_rate"] == "48.00%"
    assert row["avg_slippage"] == "0.10%"
    assert row["wf_snapshot"] == "wf_20261031.json"
    assert row["week_hit_rate"] == "45.00%"
    assert row["past_avg_hit_rate"] == "52.00%"
    assert row["drift_detected"] == "YES"
    assert row["tracked_count"] == "9"
    assert row["comparable_count"] == "0"
    assert row["paper_slippage"] == "0.12%"
    assert row["drift_symbol_count"] == "10"


def test_parse_rejects_non_report_text():
    assert parse_monthly_report("hello\n| a | b |", "2026-01") is None
    assert parse_monthly_report("", "2026-01") is None


def test_load_skips_broken_and_misnamed_files(tmp_path):
    (tmp_path / "2026-10_report.md").write_text(OCT_REPORT, encoding="utf-8")
    (tmp_path / "2026-05_report.md").write_text(MAY_REPORT, encoding="utf-8")
    (tmp_path / "2026-06_report.md").write_bytes(b"\xff\xfe\x00broken")
    (tmp_path / "2026-07_report.md").write_text("not a report", encoding="utf-8")
    (tmp_path / "latest_report.md").write_text(MAY_REPORT, encoding="utf-8")

    rows = load_monthly_reports(str(tmp_path))
    assert [r["month"] for r in rows] == ["2026-05", "2026-10"]

    df = load_monthly_report_trend(str(tmp_path))
    assert list(df.columns) == TREND_COLUMNS
    assert list(df["month"]) == ["2026-05", "2026-10"]
    oct_row = df[df["month"] == "2026-10"].iloc[0]
    assert oct_row["net_return"] == "-22.15%"
    assert oct_row["drift_symbol_count"] == "10"


def test_load_empty_dir_gives_empty_table(tmp_path):
    df = load_monthly_report_trend(str(tmp_path / "missing"))
    assert df.empty
    assert list(df.columns) == TREND_COLUMNS
    assert format_monthly_trend_markdown(df) == "データなし"


def test_build_sorts_by_month_and_formats_markdown():
    rows = [
        parse_monthly_report(OCT_REPORT, "2026-10"),
        parse_monthly_report(MAY_REPORT, "2026-05"),
    ]
    df = build_monthly_report_trend([r for r in rows if r is not None])
    assert isinstance(df, pd.DataFrame)
    assert list(df["month"]) == ["2026-05", "2026-10"]
    text = format_monthly_trend_markdown(df)
    lines = text.splitlines()
    assert lines[0].startswith("| month | net_return |")
    assert len(lines) == 4
    assert "| 2026-10 | -22.15% |" in lines[3]


# 11月の形: 市場ごとの2つの節あり（#2263・#1816）
NOV_REPORT = "\n".join(
    [
        "# StockFixer 月次レポート 2026-11",
        "",
        "## KPI サマリー",
        "",
        "| 指標 | 値 |",
        "|---|---|",
        "| Net Return | -35.00% |",
        "",
        "## Walk-Forward の市場ごとの内訳",
        "",
        "| 市場 | 銘柄数 | Net Return | Max Drawdown | Sharpe Ratio |",
        "|---|---|---|---|---|",
        "| jp | 40 | -24.29% | -30.00% | -1.50 |",
        "| us | N/A | -39.88% | -45.00% | -2.10 |",
        "",
        "## 市場別の的中率と基準（直近30日）",
        "",
        "| 市場 | 件数 | 的中率 | 多数派の基準 | 差 | rank_corr |",
        "|---|---|---|---|---|---|",
        "| jp | 500 | 51.26% | 52.00% | -0.74pt | 0.03 |",
        "| us | 800 | 50.51% | 50.50% | +0.01pt | N/A |",
        "",
        "多数派の基準は、窓の中で常に多い方の向きを言った場合の的中率。",
        "",
        "## ドリフト状況（直近30日）",
        "",
        "閾値超過銘柄数: 5",
        "",
    ]
)


def test_parse_market_rows_reads_both_sections():
    rows = parse_monthly_market_rows(NOV_REPORT, "2026-11")
    assert rows is not None
    assert [(r["section"], r["market"]) for r in rows] == [
        ("wf", "jp"),
        ("wf", "us"),
        ("baseline", "jp"),
        ("baseline", "us"),
    ]
    wf_jp, wf_us, base_jp, base_us = rows
    assert set(wf_jp) == set(MARKET_TREND_COLUMNS)
    assert wf_jp["month"] == "2026-11"
    assert wf_jp["symbol_count"] == "40"
    assert wf_jp["net_return"] == "-24.29%"
    assert wf_jp["max_drawdown"] == "-30.00%"
    assert wf_jp["sharpe_ratio"] == "-1.50"
    assert wf_jp["hit_rate"] == ""
    assert wf_us["symbol_count"] == ""
    assert wf_us["net_return"] == "-39.88%"
    assert base_jp["count"] == "500"
    assert base_jp["hit_rate"] == "51.26%"
    assert base_jp["majority_baseline"] == "52.00%"
    assert base_jp["hit_minus_majority"] == "-0.74pt"
    assert base_jp["rank_corr"] == "0.03"
    assert base_jp["net_return"] == ""
    assert base_us["hit_minus_majority"] == "+0.01pt"
    assert base_us["rank_corr"] == ""


def test_parse_market_rows_old_forms_give_no_rows():
    assert parse_monthly_market_rows(MAY_REPORT, "2026-05") == []
    assert parse_monthly_market_rows(OCT_REPORT, "2026-10") == []
    assert parse_monthly_market_rows("not a report", "2026-01") is None


def test_parse_market_rows_skips_unknown_columns():
    text = (
        NOV_REPORT.replace(
            "| 市場 | 件数 | 的中率 | 多数派の基準 | 差 | rank_corr |",
            "| 市場 | 件数 | 新しい列 | 的中率 | 多数派の基準 | 差 | rank_corr | 別の列 |",
        )
        .replace(
            "| jp | 500 | 51.26% | 52.00% | -0.74pt | 0.03 |",
            "| jp | 500 | 9.99% | 51.26% | 52.00% | -0.74pt | 0.03 | x |",
        )
        .replace(
            "| us | 800 | 50.51% | 50.50% | +0.01pt | N/A |",
            "| us | 800 | 8.88% | 50.51% | 50.50% | +0.01pt | N/A | y |",
        )
    )
    rows = parse_monthly_market_rows(text, "2026-11")
    assert rows is not None
    assert rows == parse_monthly_market_rows(NOV_REPORT, "2026-11")


def test_load_market_trend_orders_by_month_and_skips_old(tmp_path):
    (tmp_path / "2026-12_report.md").write_text(
        NOV_REPORT.replace("2026-11", "2026-12").replace("-24.29%", "-10.00%"),
        encoding="utf-8",
    )
    (tmp_path / "2026-11_report.md").write_text(NOV_REPORT, encoding="utf-8")
    (tmp_path / "2026-10_report.md").write_text(OCT_REPORT, encoding="utf-8")
    (tmp_path / "2026-07_report.md").write_text("not a report", encoding="utf-8")

    df = load_monthly_market_trend(str(tmp_path))
    assert list(df.columns) == MARKET_TREND_COLUMNS
    assert list(df["month"]) == ["2026-11"] * 4 + ["2026-12"] * 4
    wf_jp = df[(df["section"] == "wf") & (df["market"] == "jp")]
    assert list(wf_jp["net_return"]) == ["-24.29%", "-10.00%"]
    # 既定の表は変わらない
    assert list(load_monthly_report_trend(str(tmp_path)).columns) == TREND_COLUMNS


# 12月の形: 予想の上げ率の列と challenger の市場別の節あり（#2381・#2617・#3062）
DEC_REPORT = (
    NOV_REPORT.replace("2026-11", "2026-12")
    .replace(
        "| 市場 | 件数 | 的中率 | 多数派の基準 | 差 | rank_corr |\n|---|---|---|---|---|---|",
        "| 市場 | 件数 | 的中率 | 多数派の基準 | 差 | rank_corr | 予想の上げ率 |\n"
        "|---|---|---|---|---|---|---|",
    )
    .replace(
        "| jp | 500 | 51.26% | 52.00% | -0.74pt | 0.03 |",
        "| jp | 500 | 51.26% | 52.00% | -0.74pt | 0.03 | 60.00% |",
    )
    .replace(
        "| us | 800 | 50.51% | 50.50% | +0.01pt | N/A |",
        "| us | 800 | 50.51% | 50.50% | +0.01pt | N/A | N/A |",
    )
    .replace(
        "## ドリフト状況（直近30日）",
        "\n".join(
            [
                "## challenger の市場別の的中率と基準（直近30日）",
                "",
                "| 市場 | 件数 | 的中率 | 多数派の基準 | 差 | rank_corr | 予想の上げ率 |",
                "|---|---|---|---|---|---|---|",
                "| jp | 249 | 45.00% | 55.00% | -10.00pt | 0.01 | 1.61% |",
                "| us | 530 | 48.00% | 52.00% | -4.00pt | N/A | 0.38% |",
                "",
                "challenger の影の予想を、production と同じ多数派の基準で市場ごとに数えた値。",
                "",
                "## ドリフト状況（直近30日）",
            ]
        ),
    )
)


def test_parse_market_rows_reads_predicted_up_rate_and_challenger():
    rows = parse_monthly_market_rows(DEC_REPORT, "2026-12")
    assert rows is not None
    assert [(r["section"], r["market"]) for r in rows] == [
        ("wf", "jp"),
        ("wf", "us"),
        ("baseline", "jp"),
        ("baseline", "us"),
        ("challenger_baseline", "jp"),
        ("challenger_baseline", "us"),
    ]
    assert all(set(r) == set(MARKET_TREND_COLUMNS) for r in rows)
    base_jp, base_us, ch_jp, ch_us = rows[2:]
    assert base_jp["predicted_up_rate"] == "60.00%"
    assert base_us["predicted_up_rate"] == ""
    assert ch_jp["count"] == "249"
    assert ch_jp["hit_rate"] == "45.00%"
    assert ch_jp["majority_baseline"] == "55.00%"
    assert ch_jp["hit_minus_majority"] == "-10.00pt"
    assert ch_jp["rank_corr"] == "0.01"
    assert ch_jp["predicted_up_rate"] == "1.61%"
    assert ch_us["count"] == "530"
    assert ch_us["rank_corr"] == ""
    assert ch_us["predicted_up_rate"] == "0.38%"
    # production の baseline の行は、上げ率の列のほかは11月と同じ値で数も同じ
    nov = parse_monthly_market_rows(NOV_REPORT, "2026-11")
    assert nov is not None
    nov_base = [r for r in nov if r["section"] == "baseline"]
    dec_base = [r for r in rows if r["section"] == "baseline"]
    assert len(dec_base) == len(nov_base) == 2
    for dec_row, nov_row in zip(dec_base, nov_base):
        for column in MARKET_TREND_COLUMNS:
            if column in ("month", "predicted_up_rate"):
                continue
            assert dec_row[column] == nov_row[column]


def test_parse_market_rows_old_form_has_empty_predicted_up_rate():
    rows = parse_monthly_market_rows(NOV_REPORT, "2026-11")
    assert rows is not None
    assert "predicted_up_rate" in MARKET_TREND_COLUMNS
    assert [r["predicted_up_rate"] for r in rows] == [""] * 4
    assert all(r["section"] != "challenger_baseline" for r in rows)


def test_load_market_trend_keeps_challenger_rows_and_default_table(tmp_path):
    (tmp_path / "2026-12_report.md").write_text(DEC_REPORT, encoding="utf-8")
    (tmp_path / "2026-11_report.md").write_text(NOV_REPORT, encoding="utf-8")
    df = load_monthly_market_trend(str(tmp_path))
    assert list(df.columns) == MARKET_TREND_COLUMNS
    assert MARKET_TREND_COLUMNS[-1] == "predicted_up_rate"
    assert list(df["month"]) == ["2026-11"] * 4 + ["2026-12"] * 6
    challenger = df[df["section"] == "challenger_baseline"]
    assert list(challenger["market"]) == ["jp", "us"]
    assert list(challenger["predicted_up_rate"]) == ["1.61%", "0.38%"]
    baseline = df[df["section"] == "baseline"]
    assert list(baseline["predicted_up_rate"]) == ["", "", "60.00%", ""]
    # 既定の月ごとの表は列も値も変わらない
    trend = load_monthly_report_trend(str(tmp_path))
    assert list(trend.columns) == TREND_COLUMNS
    assert list(trend["net_return"]) == ["-35.00%", "-35.00%"]


def test_build_market_trend_empty():
    df = build_monthly_market_trend([])
    assert df.empty
    assert list(df.columns) == MARKET_TREND_COLUMNS
    assert format_monthly_trend_markdown(df) == "データなし"


def _old_format(df: pd.DataFrame) -> str:
    # 置き換えの前の format_monthly_trend_markdown の本文の写し（#2804）
    if df.empty:
        return "データなし"
    columns = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in values) + " |")
    return "\n".join(lines)


def _mixed_sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "month": ["2026-11", "2026-12"],
            "drift_count": [3, 0],
            "sharpe": [0.123456, float("nan")],
            # object の型にして、None を NaN にせずそのまま持たせる
            "hit_rate": pd.Series([None, "55.00%"], dtype=object),
        }
    )


def test_replaced_function_returns_same_string_as_before():
    for df in (_mixed_sample(), pd.DataFrame(columns=["month", "hit_rate"])):
        assert format_monthly_trend_markdown(df) == _old_format(df)


def test_mixed_sample_hand_written():
    expected = "\n".join(
        [
            "| month | drift_count | sharpe | hit_rate |",
            "| --- | --- | --- | --- |",
            "| 2026-11 | 3 | 0.123456 | None |",
            "| 2026-12 | 0 | nan | 55.00% |",
        ]
    )
    assert format_monthly_trend_markdown(_mixed_sample()) == expected
