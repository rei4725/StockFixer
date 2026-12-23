"""run_paper_weekly_trend.py の --with-regime（紙のレジームレバレッジの週の騰落を並べる）のテスト（#3177）。"""

import io
import json
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest


def _section(weekly):
    return {
        "benchmark_ticker": "BENCH",
        "weekly_return": weekly,
        "benchmark_return": weekly,
        "excess_return": 0.0,
        "excess_return_unscaled": 0.0,
        "exposure": 0.5,
        "excess_basis": "exposure_scaled",
        "fills": 3,
        "partial_week": False,
    }


def _write_two_weeks(directory):
    for week, start, end in [
        ("2026-W46", "2026-11-09", "2026-11-13"),
        ("2026-W47", "2026-11-16", "2026-11-20"),
    ]:
        report = {
            "week": week,
            "start": start,
            "end": end,
            "markets": {"jp": _section(0.01), "us": _section(0.02)},
        }
        (directory / f"{week}.json").write_text(json.dumps(report), encoding="utf-8")


def _log_row(row_id, jst_day, equity):
    # 日本時間の 07:30 は UTC の前の日の 22:30
    executed = datetime.fromisoformat(f"{jst_day}T07:30:00+09:00").astimezone(timezone.utc)
    return SimpleNamespace(
        id=row_id,
        executed_at=executed,
        action="hold",
        reason="daily_noop",
        shares=1.0,
        equity_now_jpy=equity,
        equity_at_entry_jpy=None,
        stop_price_jpy=None,
        maintenance_ratio=None,
        spy_price_usd=None,
        usdjpy_rate=None,
    )


def _run(monkeypatch, *args):
    import run_paper_weekly_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_paper_weekly_trend.py", *args])
    cli.main()


def test_with_regime_appends_weekly_return_matched_by_week(tmp_path, monkeypatch, capsys):
    import run_paper_weekly_trend as cli

    data = tmp_path / "paper"
    data.mkdir()
    _write_two_weeks(data)
    rows = [
        _log_row(1, "2026-11-08", 1000.0),
        _log_row(2, "2026-11-12", 1050.0),
        _log_row(3, "2026-11-15", 1100.0),
        _log_row(4, "2026-11-22", 990.0),
    ]
    monkeypatch.setattr(cli, "load_regime_leverage_log", lambda: rows)
    _run(monkeypatch, "--dir", str(data), "--format", "csv", "--with-regime")

    df = pd.read_csv(io.StringIO(capsys.readouterr().out))
    assert df.columns[-1] == "regime_weekly_return"
    assert list(zip(df["week"], df["market"])) == [
        ("2026-W46", "jp"),
        ("2026-W46", "us"),
        ("2026-W47", "jp"),
        ("2026-W47", "us"),
    ]
    w46 = 1100.0 / 1000.0 - 1.0
    w47 = 990.0 / 1100.0 - 1.0
    assert list(df["regime_weekly_return"]) == pytest.approx([w46, w46, w47, w47])


def test_with_regime_empties_week_without_weekend_row_while_holding(tmp_path, monkeypatch, capsys):
    # W47 の次の土日（11-21・11-22）に週次の回の行が無く、金曜の行（持ち高あり）だけがある（#3797）
    import run_paper_weekly_trend as cli

    data = tmp_path / "paper"
    data.mkdir()
    _write_two_weeks(data)
    rows = [
        _log_row(1, "2026-11-08", 1000.0),
        _log_row(2, "2026-11-15", 1100.0),
        _log_row(3, "2026-11-20", 990.0),
    ]
    monkeypatch.setattr(cli, "load_regime_leverage_log", lambda: iter(rows))
    _run(monkeypatch, "--dir", str(data), "--format", "csv", "--with-regime")

    df = pd.read_csv(io.StringIO(capsys.readouterr().out))
    w46 = 1100.0 / 1000.0 - 1.0
    assert list(df["regime_weekly_return"].iloc[:2]) == pytest.approx([w46, w46])
    assert df["regime_weekly_return"].iloc[2:].isna().all()


def test_without_regime_does_not_read_log(tmp_path, monkeypatch, capsys):
    import run_paper_weekly_trend as cli

    data = tmp_path / "paper"
    data.mkdir()
    _write_two_weeks(data)

    def _fail():
        raise AssertionError("--with-regime を渡さないときは読まない")

    monkeypatch.setattr(cli, "load_regime_leverage_log", _fail)
    _run(monkeypatch, "--dir", str(data), "--format", "csv")

    out = capsys.readouterr().out
    assert "regime_weekly_return" not in out
