"""採点の JSON の daily_rank_corr_tstat を日ごとの行にした表と、その CLI の引数のテスト（#2703）。"""

import io
import json
import math
import sys

import pandas as pd
import pytest


def _tstat(t, n_days, lag=0, by_market=None):
    return {
        "window": "four_week",
        "lag": lag,
        "daily_rank_corr_t": t,
        "daily_rank_corr_n_days": n_days,
        "by_market": by_market or {},
    }


def _section(tstat=None, version_since=None):
    section: dict = {"n_scored": 10, "direction_accuracy": 0.5, "by_market": {}}
    if tstat is not None:
        section["daily_rank_corr_tstat"] = tstat
    if version_since is not None:
        section["version_since"] = version_since
    return section


def _report(day, models):
    return {"date": day, "models": models}


def _new_report(day="2026-12-04"):
    prod = _tstat(
        2.02,
        15,
        lag=0,
        by_market={
            "us": {"daily_rank_corr_t": 1.14, "daily_rank_corr_n_days": 15},
            "jp": {"daily_rank_corr_t": 1.75, "daily_rank_corr_n_days": 15},
        },
    )
    return _report(
        day,
        {
            "production": {
                "1": _section(prod, version_since="2026-11-20T00:00:00+00:00"),
                "5": _section(_tstat(None, 3, lag=4)),
            },
            "challenger": {"1": _section(_tstat(0.08, 6), version_since=None)},
        },
    )


def test_rank_corr_t_rows_all_and_by_market():
    from src.reporting.accuracy_trend import build_rank_corr_t_trend

    df = build_rank_corr_t_trend([_new_report()])

    assert list(df.columns) == [
        "date",
        "model",
        "horizon",
        "market",
        "daily_rank_corr_t",
        "daily_rank_corr_n_days",
        "daily_rank_corr_n_trading_days",
        "lag",
        "version_since",
    ]
    keys = list(zip(df["model"], df["horizon"], df["market"]))
    # 全体（ALL）の後ろに by_market を市場の名前の順に並べる
    assert keys == [
        ("production", "1", "ALL"),
        ("production", "1", "jp"),
        ("production", "1", "us"),
        ("production", "5", "ALL"),
        ("challenger", "1", "ALL"),
    ]
    assert list(df["daily_rank_corr_t"][:3]) == pytest.approx([2.02, 1.75, 1.14])
    assert list(df["daily_rank_corr_n_days"]) == pytest.approx([15, 15, 15, 3, 6])
    # lag は欄の値を市場の行にも写す
    assert list(df["lag"]) == pytest.approx([0, 0, 0, 4, 0])
    # t が None（日数が足りない）の欄は値を空にして行を残す
    assert math.isnan(df["daily_rank_corr_t"].iloc[3])
    assert df["daily_rank_corr_t"].iloc[4] == pytest.approx(0.08)


def test_rank_corr_t_copies_version_since():
    from src.reporting.accuracy_trend import build_rank_corr_t_trend

    df = build_rank_corr_t_trend([_new_report()])

    prod_h1 = df[(df["model"] == "production") & (df["horizon"] == "1")]
    assert set(prod_h1["version_since"]) == {"2026-11-20T00:00:00+00:00"}
    # 鍵の無い欄・None は空の文字列
    assert list(df[df["model"] == "challenger"]["version_since"]) == [""]
    assert list(df[df["horizon"] == "5"]["version_since"]) == [""]


def test_rank_corr_t_skips_old_json_without_key():
    from src.reporting.accuracy_trend import build_rank_corr_t_trend

    old = _report("2026-11-01", {"production": {"1": _section()}})
    df = build_rank_corr_t_trend([old, _new_report("2026-12-04")])

    # 鍵の無い古い JSON の日は行を作らない
    assert "2026-11-01" not in set(df["date"])
    assert set(df["date"]) == {"2026-12-04"}


def test_rank_corr_t_empty_and_broken_reports():
    from src.reporting.accuracy_trend import build_rank_corr_t_trend

    df = build_rank_corr_t_trend([{"date": "2026-11-01"}])
    assert df.empty
    assert "daily_rank_corr_t" in df.columns


def _write(directory, reports):
    for report in reports:
        (directory / f"{report['date']}.json").write_text(json.dumps(report), encoding="utf-8")


def _run(monkeypatch, *args):
    import run_accuracy_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_accuracy_trend.py", *args])
    cli.main()


def test_cli_rank_corr_t_csv_with_filters(tmp_path, monkeypatch, capsys):
    _write(
        tmp_path,
        [
            _report("2026-11-01", {"production": {"1": _section()}}),
            _new_report("2026-12-03"),
            _new_report("2026-12-04"),
        ],
    )
    _run(
        monkeypatch,
        *["--dir", str(tmp_path), "--rank-corr-t", "--format", "csv"],
        *["--model", "production", "--market", "jp", "--tail", "1"],
    )
    df = pd.read_csv(io.StringIO(capsys.readouterr().out))

    assert list(df["date"]) == ["2026-12-04"]
    assert list(df["market"]) == ["jp"]
    assert df["daily_rank_corr_t"].iloc[0] == pytest.approx(1.75)
    # 移動平均の列は無い
    assert not [c for c in df.columns if "_ma" in c]


def test_cli_rank_corr_t_markdown(tmp_path, monkeypatch, capsys):
    _write(tmp_path, [_new_report("2026-12-04")])
    _run(monkeypatch, "--dir", str(tmp_path), "--rank-corr-t")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == (
        "| date | model | horizon | market | daily_rank_corr_t | daily_rank_corr_n_days"
        " | daily_rank_corr_n_trading_days | lag | version_since |"
    )
    assert len(lines) == 2 + 5


def _short_section(t_all, t_jp, t_us, n_trading=None, market_n_days=2, all_n_days=4):
    """#3510 の前に取引日2日で書かれた欄の形（n_trading=None は #2941 の前の鍵の無い形）。"""

    def values(t):
        out = {"daily_rank_corr_t": t, "daily_rank_corr_n_days": market_n_days}
        if n_trading is not None:
            out["daily_rank_corr_n_trading_days"] = n_trading
        return out

    tstat = _tstat(t_all, all_n_days, by_market={"jp": values(t_jp), "us": values(t_us)})
    if n_trading is not None:
        tstat["daily_rank_corr_n_trading_days"] = n_trading
    return _section(tstat)


def test_rank_corr_t_blank_for_short_window_written_before_3510():
    from src.reporting.accuracy_trend import build_rank_corr_t_trend

    reports = [
        # 12-10 の形: 取引日の数の鍵が無く、市場ごとの日数が 2
        _report("2026-12-10", {"production": {"1": _short_section(4.35, 36.47, 4.48)}}),
        # 12-17 の形: t の数があり、取引日の数が 2
        _report("2026-12-17", {"challenger": {"1": _short_section(4.885, 3.05, 166.07, 2)}}),
        # 取引日5日以上の欄の t は今の値のまま
        _report(
            "2026-12-18",
            {"challenger": {"1": _short_section(2.1, 1.2, 0.9, 5, market_n_days=5)}},
        ),
    ]
    df = build_rank_corr_t_trend(reports)

    short = df[df["date"].isin(["2026-12-10", "2026-12-17"])]
    assert len(short) == 6
    assert short["daily_rank_corr_t"].isna().all()
    kept = df[df["date"] == "2026-12-18"]
    assert list(kept["market"]) == ["ALL", "jp", "us"]
    assert list(kept["daily_rank_corr_t"]) == pytest.approx([2.1, 1.2, 0.9])


def test_rank_corr_t_n_trading_days_column_and_fallback_for_old_json():
    from src.reporting.accuracy_trend import build_rank_corr_t_trend

    reports = [
        _report("2026-12-10", {"production": {"1": _short_section(4.35, 36.47, 4.48)}}),
        _report("2026-12-17", {"challenger": {"1": _short_section(4.885, 3.05, 166.07, 2)}}),
        # 鍵が無く、市場ごとの日数が 6 と 9: 全体は市場の最大、市場は自分の日数とみなす
        _report(
            "2026-12-11",
            {
                "production": {
                    "1": _section(
                        _tstat(
                            2.5,
                            15,
                            by_market={
                                "jp": {"daily_rank_corr_t": 1.5, "daily_rank_corr_n_days": 6},
                                "us": {"daily_rank_corr_t": 2.0, "daily_rank_corr_n_days": 9},
                            },
                        )
                    )
                }
            },
        ),
        # 鍵も by_market も無い欄の全体は、全体の日数とみなす
        _report("2026-12-12", {"production": {"1": _section(_tstat(1.0, 3))}}),
    ]
    df = build_rank_corr_t_trend(reports).set_index(["date", "market"])
    days = df["daily_rank_corr_n_trading_days"]

    assert [days[("2026-12-10", m)] for m in ("ALL", "jp", "us")] == [2, 2, 2]
    assert [days[("2026-12-17", m)] for m in ("ALL", "jp", "us")] == [2, 2, 2]
    assert [days[("2026-12-11", m)] for m in ("ALL", "jp", "us")] == [9, 6, 9]
    assert days[("2026-12-12", "ALL")] == 3
    assert math.isnan(df.loc[("2026-12-12", "ALL"), "daily_rank_corr_t"])
    t_values = [df.loc[("2026-12-11", m), "daily_rank_corr_t"] for m in ("ALL", "jp", "us")]
    assert t_values == pytest.approx([2.5, 1.5, 2.0])


def test_rank_corr_t_n_trading_days_empty_when_unknown():
    from src.reporting.accuracy_trend import build_rank_corr_t_trend

    tstat = {"lag": 0, "daily_rank_corr_t": 3.0, "by_market": {"jp": {"daily_rank_corr_t": 2.0}}}
    df = build_rank_corr_t_trend([_report("2026-12-01", {"production": {"1": _section(tstat)}})])

    # 取引日の数も日数も無い欄は、数を空にし、t も読めないとして空にする
    assert df["daily_rank_corr_n_trading_days"].isna().all()
    assert df["daily_rank_corr_t"].isna().all()


def test_cli_rank_corr_t_and_four_week_are_exclusive(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--dir", str(tmp_path), "--rank-corr-t", "--four-week")
