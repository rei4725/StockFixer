"""run_accuracy_breakdown_trend.py（採点の内訳の流れの表の CLI）のテスト（#2282）。

期待値は、下の偽の入力から手で計算した値で書く。JSON の作り方は
test_accuracy_breakdown_trend.py を写す。
"""

import io
import json
import sys

import pandas as pd
import pytest


def _bucket(n, acc):
    return {
        "n_scored": n,
        "direction_accuracy": acc,
        "mean_abs_error": 0.01,
        "majority_baseline_accuracy": 0.5,
        "hit_rate_minus_majority": acc - 0.5,
        "predicted_up_rate": 0.5,
        "rank_corr": 0.1,
    }


def _section(by_sector, by_magnitude):
    return {
        "n_scored": 100,
        "direction_accuracy": 0.5,
        "by_market": {},
        "by_sector": by_sector,
        "by_magnitude": by_magnitude,
    }


def _write(dir_path, day, models):
    report = {"date": day, "generated_at": f"{day}T09:00:00+00:00", "models": models}
    (dir_path / f"{day}.json").write_text(json.dumps(report), encoding="utf-8")


def _write_two_days(dir_path):
    _write(
        dir_path,
        "2026-11-02",
        {
            "production": {
                "1": _section(
                    {"Tech": _bucket(10, 0.4), "Energy": _bucket(5, 0.8)},
                    {"q1": _bucket(4, 0.5), "q2": _bucket(4, 0.75)},
                )
            },
            "challenger": {"1": _section({"Tech": _bucket(2, 1.0)}, {})},
        },
    )
    _write(
        dir_path,
        "2026-11-03",
        {
            "production": {
                "1": _section({"Tech": _bucket(30, 0.6), "Energy": _bucket(5, 0.6)}, {})
            },
            "challenger": {"1": _section({"Tech": _bucket(2, 0.5)}, {"q1": _bucket(6, 0.5)})},
        },
    )


def _markdown_rows(text):
    lines = text.splitlines()
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = [
        dict(zip(header, (c.strip() for c in line.strip("|").split("|")))) for line in lines[2:]
    ]
    return header, rows


def _run(monkeypatch, argv):
    import run_accuracy_breakdown_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_accuracy_breakdown_trend.py"] + argv)
    cli.main()


@pytest.fixture
def accuracy_dir(tmp_path):
    directory = tmp_path / "accuracy"
    directory.mkdir()
    _write_two_days(directory)
    return directory


def test_cli_default_is_sector_summary_markdown(accuracy_dir, monkeypatch, capsys):
    _run(monkeypatch, ["--dir", str(accuracy_dir)])
    header, rows = _markdown_rows(capsys.readouterr().out)

    assert header[:4] == ["model", "horizon", "kind", "bucket"]
    assert "direction_accuracy_wavg" in header
    assert "date" not in header
    # challenger の Tech・production の Energy と Tech の3行
    assert [(r["model"], r["bucket"]) for r in rows] == [
        ("challenger", "Tech"),
        ("production", "Energy"),
        ("production", "Tech"),
    ]
    assert {r["kind"] for r in rows} == {"sector"}
    by_key = {(r["model"], r["bucket"]): r for r in rows}
    # (0.4*10 + 0.6*30) / 40 = 0.55
    assert by_key[("production", "Tech")]["direction_accuracy_wavg"] == "0.5500"
    assert by_key[("production", "Tech")]["n_scored_total"] == "40.0000"
    assert by_key[("production", "Tech")]["n_days"] == "2"
    # (0.8*5 + 0.6*5) / 10 = 0.7
    assert by_key[("production", "Energy")]["direction_accuracy_wavg"] == "0.7000"
    # (1.0*2 + 0.5*2) / 4 = 0.75
    assert by_key[("challenger", "Tech")]["direction_accuracy_wavg"] == "0.7500"


def test_cli_daily_view_filters_model(accuracy_dir, monkeypatch, capsys):
    _run(monkeypatch, ["--dir", str(accuracy_dir), "--view", "daily", "--model", "production"])
    header, rows = _markdown_rows(capsys.readouterr().out)

    assert header[:5] == ["date", "model", "horizon", "kind", "bucket"]
    assert "direction_accuracy_wavg" not in header
    # production の日ごとの行だけ（2日×2業種）。challenger の2行は出ない
    assert len(rows) == 4
    assert {r["model"] for r in rows} == {"production"}
    assert [(r["date"], r["bucket"]) for r in rows] == [
        ("2026-11-02", "Energy"),
        ("2026-11-02", "Tech"),
        ("2026-11-03", "Energy"),
        ("2026-11-03", "Tech"),
    ]
    tech_1103 = rows[3]
    assert tech_1103["n_scored"] == "30.0000"
    assert tech_1103["direction_accuracy"] == "0.6000"


def test_cli_magnitude_csv_to_output(accuracy_dir, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.csv"
    argv = ["--dir", str(accuracy_dir), "--kind", "magnitude", "--format", "csv"]
    _run(monkeypatch, argv + ["--output", str(out)])

    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, dtype={"horizon": str})
    assert set(df["kind"]) == {"magnitude"}
    assert list(zip(df["model"], df["bucket"])) == [
        ("challenger", "q1"),
        ("production", "q1"),
        ("production", "q2"),
    ]
    q2 = df[(df["model"] == "production") & (df["bucket"] == "q2")].iloc[0]
    assert q2["n_days"] == 1
    assert q2["n_scored_total"] == pytest.approx(4.0)
    assert q2["direction_accuracy_wavg"] == pytest.approx(0.75)
    challenger_q1 = df[df["model"] == "challenger"].iloc[0]
    assert challenger_q1["first_date"] == "2026-11-03"
    assert challenger_q1["n_scored_total"] == pytest.approx(6.0)


def test_cli_window_limits_weighted_average_days(accuracy_dir, monkeypatch, capsys):
    from src.reporting.accuracy_breakdown_trend import (
        load_breakdown_trend,
        summarize_breakdown_trend,
    )

    _run(monkeypatch, ["--dir", str(accuracy_dir), "--window", "1", "--format", "csv"])
    out = capsys.readouterr().out

    # 本体を同じ書き方で呼んだものと同じ
    expected = summarize_breakdown_trend(
        load_breakdown_trend(str(accuracy_dir), kind="sector"), window=1
    ).to_csv(index=False)
    assert out == expected
    df = pd.read_csv(io.StringIO(out), dtype={"horizon": str})
    tech = df[(df["model"] == "production") & (df["bucket"] == "Tech")].iloc[0]
    # 直近1日（2026-11-03）だけ。既定の5日なら (0.4*10 + 0.6*30) / 40 = 0.55
    assert tech["direction_accuracy_wavg"] == pytest.approx(0.6)
    assert tech["n_scored_total"] == pytest.approx(30.0)
    assert tech["n_days"] == 1
