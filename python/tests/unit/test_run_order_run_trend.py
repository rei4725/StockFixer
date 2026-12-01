"""run_order_run_trend.py（8:50 の発注の要約の流れの表の CLI）の枝のテスト（#2398）。

CLI のモジュールの load_order_run_summaries を差し替え、DB を読まずに、受けた引数と出力を確かめる。
"""

import sys
from datetime import datetime, timezone

import pandas as pd
import pytest

from src.reporting.order_run_trend import OrderRunRecord


def _record(run_id, market, run_at, buy, turnover):
    return OrderRunRecord(
        run_id=run_id,
        market=market,
        mode="paper",
        run_at=run_at,
        buy_orders=buy,
        sell_orders=1,
        short_orders=0,
        skipped=2,
        skipped_min_change=0,
        total_turnover=turnover,
        min_change_ratio=None,
    )


_RECORDS = [
    _record("r1", "jp", datetime(2026, 11, 2, 23, 50, tzinfo=timezone.utc), 3, 1000.0),
    _record("r2", "jp", datetime(2026, 11, 2, 23, 55, tzinfo=timezone.utc), 1, 500.0),
    _record("r3", "us", datetime(2026, 11, 3, 14, 30, tzinfo=timezone.utc), 2, 2000.0),
]


@pytest.fixture
def calls(monkeypatch):
    """load_order_run_summaries を差し替え、受けた引数を記録する。"""
    import run_order_run_trend as cli

    received = []

    def fake_load(since=None, until=None, market=None):
        received.append({"since": since, "until": until, "market": market})
        return [r for r in _RECORDS if market is None or r.market == market]

    monkeypatch.setattr(cli, "load_order_run_summaries", fake_load)
    return received


def _run(monkeypatch, *args):
    import run_order_run_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_order_run_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_no_args_prints_markdown_and_passes_none(calls, monkeypatch, capsys):
    _run(monkeypatch)
    lines = capsys.readouterr().out.splitlines()

    assert calls == [{"since": None, "until": None, "market": None}]
    assert lines[0].startswith("| date | market | mode | runs |")
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    assert [(r["date"], r["market"], r["runs"], r["buy_orders"]) for r in rows] == [
        ("2026-11-02", "jp", "2", "4"),
        ("2026-11-03", "us", "1", "2"),
    ]
    assert [float(r["total_turnover"]) for r in rows] == pytest.approx([1500.0, 2000.0])


def test_since_until_market_are_passed_to_loader(calls, monkeypatch, capsys):
    _run(monkeypatch, "--since", "2026-11-01", "--until", "2026-11-05T09:00", "--market", "us")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    # datetime.fromisoformat で読んだ値がそのまま渡る（tz なし）
    assert calls == [
        {
            "since": datetime(2026, 11, 1),
            "until": datetime(2026, 11, 5, 9, 0),
            "market": "us",
        }
    ]
    assert [(r["date"], r["market"]) for r in rows] == [("2026-11-03", "us")]


def test_bad_since_exits_without_reading(calls, monkeypatch):
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--since", "not-a-date")
    assert calls == []


def test_no_rows_prints_no_data(monkeypatch, capsys):
    import run_order_run_trend as cli

    monkeypatch.setattr(cli, "load_order_run_summaries", lambda **_: [])
    _run(monkeypatch)

    assert capsys.readouterr().out == "データなし\n"


def test_csv_output_writes_file_and_not_stdout(calls, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.csv"
    _run(monkeypatch, "--format", "csv", "--output", str(out))

    # --output を渡したときは標準出力に書かない
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out)
    assert list(df.columns[:4]) == ["date", "market", "mode", "runs"]
    assert list(zip(df["date"], df["market"], df["runs"])) == [
        ("2026-11-02", "jp", 2),
        ("2026-11-03", "us", 1),
    ]
    assert list(df["total_turnover"]) == pytest.approx([1500.0, 2000.0])


def test_csv_without_output_prints_csv(calls, monkeypatch, capsys):
    _run(monkeypatch, "--format", "csv", "--market", "jp")
    lines = capsys.readouterr().out.splitlines()

    assert calls[0]["market"] == "jp"
    assert lines[0].startswith("date,market,mode,runs,")
    assert len(lines) == 2
    assert lines[1].startswith("2026-11-02,jp,paper,2,4,")
