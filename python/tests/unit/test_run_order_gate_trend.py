"""run_order_gate_trend.py（発注の回の記録の流れの表の CLI）のテスト（#2281）。"""

import json
import sys

import pandas as pd


def _morning(day):
    return {
        "date": day,
        "written_at": f"{day}T08:50:00+09:00",
        "market": "jp",
        "mode": "paper",
        "entry_error": None,
        "token_error": None,
        "trading_stopped": False,
        "correlation_blocked": False,
        "buy_orders": 0,
        "sell_orders": 1,
        "short_orders": 0,
        "skipped": 240,
        "errors": 0,
        "skip_reasons": {"sector_cap": 211, "max_orders_per_run": 24},
        "sl_tp_unevaluable_symbols": [],
        "sl_tp_unevaluable_count": 0,
        "held_without_prediction_symbols": [],
        "held_without_prediction_count": 0,
    }


def _rule(day):
    return {
        "date": day,
        "written_at": f"{day}T16:30:00+09:00",
        "market": "jp",
        "allow_new_buys": True,
        "new_buy_step_error": None,
        "skip_reasons": {"no_signal": 140, "sell_not_held": 54},
        "buy_orders": 0,
        "sell_orders": 0,
        "skipped": 194,
        "errors": 0,
        "unavailable_count": 0,
        "unavailable_held_count": 0,
        "unjudged_held_symbols": ["3350"],
        "unjudged_held_count": 1,
    }


def _write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _write_two_days(directory):
    for day in ("2026-11-12", "2026-11-13"):
        _write(directory / f"{day}.json", _morning(day))
        _write(directory / "rule" / f"{day}.json", _rule(day))


def _rows(lines):
    # Markdown の表の頭の2行を除いた行の date と route
    return [tuple(c.strip() for c in line.strip("|").split("|")[:2]) for line in lines[2:]]


def test_cli_markdown_has_both_routes(tmp_path, monkeypatch, capsys):
    import run_order_gate_trend as cli

    _write_two_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_order_gate_trend.py", "--dir", str(tmp_path)])
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("| date | route |")
    assert _rows(lines) == [
        ("2026-11-12", "0850"),
        ("2026-11-12", "1630"),
        ("2026-11-13", "0850"),
        ("2026-11-13", "1630"),
    ]


def test_cli_route_1630_keeps_only_rule_rows(tmp_path, monkeypatch, capsys):
    import run_order_gate_trend as cli

    _write_two_days(tmp_path)
    argv = ["run_order_gate_trend.py", "--dir", str(tmp_path), "--route", "1630"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert _rows(lines) == [("2026-11-12", "1630"), ("2026-11-13", "1630")]


def test_cli_csv_tail_keeps_last_day_per_route(tmp_path, monkeypatch, capsys):
    import run_order_gate_trend as cli

    _write_two_days(tmp_path)
    out = tmp_path / "out.csv"
    argv = ["run_order_gate_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, dtype=str)
    assert list(zip(df["date"], df["route"])) == [
        ("2026-11-13", "0850"),
        ("2026-11-13", "1630"),
    ]
