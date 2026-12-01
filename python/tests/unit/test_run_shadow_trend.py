"""run_shadow_trend.py（影の比べの記録の流れの表の CLI）の枝のテスト（#2397）。"""

import json
import sys

import pandas as pd
import pytest


def _write_three_weeks(directory):
    """3週分の影の比べの JSON を書く（2週目と3週目は challenger が勝たない）。"""
    weeks = [
        ("2026-W44", 0.50, 0.55, True),
        ("2026-W45", 0.52, 0.48, False),
        ("2026-W46", 0.54, 0.50, False),
    ]
    for week, prod, chal, wins in weeks:
        record = {
            "week": week,
            "written_at": f"{week}T00:00:00+00:00",
            "window_days": 28,
            "production_hit_rate": prod,
            "challenger_hit_rate": chal,
            "challenger_wins": wins,
            "challenger_constant": False,
            "promoted": False,
        }
        (directory / f"{week}.json").write_text(json.dumps(record), encoding="utf-8")


def _run(monkeypatch, *args):
    import run_shadow_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_shadow_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_no_args_prints_markdown_for_all_weeks(tmp_path, monkeypatch, capsys):
    _write_three_weeks(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path))
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| week | written_at | window_days |")
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    assert [r["week"] for r in rows] == ["2026-W44", "2026-W45", "2026-W46"]
    assert [float(r["hit_rate_diff"]) for r in rows] == pytest.approx([0.05, -0.04, -0.04])
    assert [r["challenger_not_win_streak"] for r in rows] == ["0", "1", "2"]


def test_tail_keeps_last_weeks_with_streak_counted_before(tmp_path, monkeypatch, capsys):
    _write_three_weeks(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--tail", "2")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [r["week"] for r in rows] == ["2026-W45", "2026-W46"]
    # 続いた数は絞り込む前の3週で数えた値のまま
    assert [r["challenger_not_win_streak"] for r in rows] == ["1", "2"]


def test_csv_prints_to_stdout(tmp_path, monkeypatch, capsys):
    _write_three_weeks(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--format", "csv")
    out = capsys.readouterr().out

    assert out.startswith("week,written_at,window_days,")
    assert len(out.splitlines()) == 4


def test_output_writes_csv_file_and_not_stdout(tmp_path, monkeypatch, capsys):
    shadow_dir = tmp_path / "shadow"
    shadow_dir.mkdir()
    _write_three_weeks(shadow_dir)
    out = tmp_path / "out.csv"
    _run(
        monkeypatch,
        *["--dir", str(shadow_dir), "--tail", "1", "--format", "csv", "--output", str(out)],
    )

    # --output を渡したときは標準出力に書かない
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out)
    assert list(df["week"]) == ["2026-W46"]
    assert df["challenger_hit_rate"].iloc[0] == pytest.approx(0.50)
    assert df["challenger_not_win_streak"].iloc[0] == 2


def test_output_writes_markdown_file(tmp_path, monkeypatch, capsys):
    shadow_dir = tmp_path / "shadow"
    shadow_dir.mkdir()
    _write_three_weeks(shadow_dir)
    out = tmp_path / "out.md"
    _run(monkeypatch, "--dir", str(shadow_dir), "--output", str(out))

    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("| week |")
    assert len(_table_rows(lines)) == 3
