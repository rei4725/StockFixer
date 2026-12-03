"""run_accuracy_trend.py（採点の JSON の流れの表の CLI）の枝のテスト（#2280）。"""

import io
import json
import re
import sys

import pandas as pd
import pytest


def _four_week(acc, by_market=None):
    return {
        "n_scored": 100,
        "direction_accuracy": acc,
        "majority_baseline_accuracy": 0.5,
        "hit_rate_minus_majority": acc - 0.5,
        "rank_corr": 0.05,
        "predicted_up_rate": 0.6,
        "n_days": 18,
        "daily_direction_accuracy_mean": acc,
        "by_market": by_market or {},
    }


def _section(acc, four_week_acc, by_market=None):
    return {
        "n_scored": 10,
        "direction_accuracy": acc,
        "mean_abs_error": 0.01,
        "majority_baseline_accuracy": 0.5,
        "hit_rate_minus_majority": acc - 0.5,
        "rank_corr": 0.1,
        "predicted_up_rate": 0.7,
        "four_week": _four_week(four_week_acc, {"jp": _four_week(four_week_acc + 0.01)}),
        "top_misses": [],
        "by_market": by_market or {},
        "by_sector": {},
    }


def _model(acc, four_week_acc):
    jp = _section(acc + 0.05, four_week_acc + 0.01)
    return {"1": _section(acc, four_week_acc, {"jp": jp})}


def _write_two_days(directory):
    """2日分、2モデル（production・challenger）、2市場（ALL・jp）の採点の JSON を書く。"""
    for day, prod_acc, chal_acc in [("2026-11-02", 0.5, 0.4), ("2026-11-03", 0.7, 0.6)]:
        report = {"date": day, "generated_at": f"{day}T09:00:00+00:00", "window_days": 28}
        report["models"] = {
            "production": _model(prod_acc, 0.52),
            "challenger": _model(chal_acc, 0.48),
        }
        (directory / f"{day}.json").write_text(json.dumps(report), encoding="utf-8")


def _run(monkeypatch, *args):
    import run_accuracy_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_accuracy_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_no_args_prints_markdown_with_moving_average(tmp_path, monkeypatch, capsys):
    _write_two_days(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path))
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| date | model | horizon | market |")
    assert set(lines[1].replace("|", "").split()) == {"---"}
    assert "direction_accuracy_ma5" in lines[0]
    rows = _table_rows(lines)
    # 2日 × 2モデル × 2市場
    assert len(rows) == 8
    assert {(r["model"], r["market"]) for r in rows} == {
        ("production", "ALL"),
        ("production", "jp"),
        ("challenger", "ALL"),
        ("challenger", "jp"),
    }


def test_model_and_market_filter_rows(tmp_path, monkeypatch, capsys):
    _write_two_days(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--model", "challenger", "--market", "jp")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["date"], r["model"], r["market"]) for r in rows] == [
        ("2026-11-02", "challenger", "jp"),
        ("2026-11-03", "challenger", "jp"),
    ]
    assert [float(r["direction_accuracy"]) for r in rows] == pytest.approx([0.45, 0.65])


def test_tail_csv_output_keeps_last_day_per_group(tmp_path, monkeypatch, capsys):
    _write_two_days(tmp_path)
    out = tmp_path / "out.csv"
    _run(
        monkeypatch,
        *["--dir", str(tmp_path), "--tail", "1", "--format", "csv", "--output", str(out)],
    )

    # --output を渡したときは標準出力に書かない
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out)
    # 組（model・horizon・market）ごとに最後の日の1行だけが残る
    assert len(df) == 4
    assert set(df["date"]) == {"2026-11-03"}
    assert sorted(zip(df["model"], df["market"])) == [
        ("challenger", "ALL"),
        ("challenger", "jp"),
        ("production", "ALL"),
        ("production", "jp"),
    ]
    prod_all = df[(df["model"] == "production") & (df["market"] == "ALL")].iloc[0]
    assert prod_all["direction_accuracy"] == pytest.approx(0.7)
    # 移動平均は絞り込む前の2日で計算した値のまま
    assert prod_all["direction_accuracy_ma5"] == pytest.approx(0.6)


def test_four_week_prints_four_week_rows_without_moving_average(tmp_path, monkeypatch, capsys):
    _write_two_days(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--four-week")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| date | model | horizon | market |")
    assert "n_days" in lines[0]
    rows = _table_rows(lines)
    # 移動平均の列（<物差し>_ma<window>）が無い
    assert not [c for c in rows[0] if re.search(r"_ma\d+$", c)]
    assert len(rows) == 8
    prod = [r for r in rows if r["model"] == "production"]
    # four_week の欄の値（日ごとの値 0.5・0.7 ではない）
    assert [float(r["direction_accuracy"]) for r in prod if r["market"] == "ALL"] == pytest.approx(
        [0.52, 0.52]
    )
    assert [float(r["direction_accuracy"]) for r in prod if r["market"] == "jp"] == pytest.approx(
        [0.53, 0.53]
    )


def test_window_sets_moving_average_column_and_values(tmp_path, monkeypatch, capsys):
    from src.reporting.accuracy_trend import load_accuracy_trend

    _write_two_days(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--window", "1", "--format", "csv")
    out = capsys.readouterr().out

    # 本体を同じ書き方で呼んだものと同じ
    assert out == load_accuracy_trend(str(tmp_path), window=1).to_csv(index=False)
    df = pd.read_csv(io.StringIO(out))
    # 移動平均の列の名前は渡した日数に従う
    assert "direction_accuracy_ma1" in df.columns
    assert not [c for c in df.columns if c.endswith("_ma5")]
    prod_all = df[(df["model"] == "production") & (df["market"] == "ALL")]
    # 1日の窓はその日の値のまま（既定の5日なら2日目は (0.5 + 0.7) / 2 = 0.6）
    assert list(prod_all["direction_accuracy_ma1"]) == pytest.approx([0.5, 0.7])


def test_window_three_names_markdown_column(tmp_path, monkeypatch, capsys):
    _write_two_days(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--window", "3")
    header = capsys.readouterr().out.splitlines()[0]

    assert "direction_accuracy_ma3" in header
    assert "direction_accuracy_ma5" not in header
