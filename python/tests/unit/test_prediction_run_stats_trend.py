"""reporting/prediction_run_stats_trend と CLI のテスト（#2460）。"""

import json
import math
import sys

from src.reporting.prediction_run_stats_trend import (
    TREND_COLUMNS,
    format_run_stats_markdown,
    load_run_stats_trend,
    top_filled_feature,
)


def _group(market, horizon, total, upper, lower, features):
    return {
        "market": market,
        "horizon": horizon,
        "total": total,
        "clipped_upper": upper,
        "clipped_lower": lower,
        "no_atr": 1,
        "fill_total": sum(features.values()),
        "filled_symbols": 2,
        "filled_features": features,
    }


def _write(directory, date, label, groups):
    payload = {"date": date, "label": label, "recorded_at": "x", "groups": groups}
    (directory / f"{date}_{label}.json").write_text(json.dumps(payload), encoding="utf-8")


def _fill_two_days(tmp_path):
    # 書く順を日・label の順とずらし、読む側で並ぶことを確かめる
    _write(
        tmp_path,
        "2026-12-02",
        "unified",
        [
            _group("us", 5, 40, 3, 1, {"rsi": 2, "atr": 2}),
            _group("jp", 5, 50, 5, 0, {"vix": 4, "rsi": 1}),
        ],
    )
    _write(tmp_path, "2026-12-01", "unified_all", [_group("jp", 5, 10, 0, 2, {})])
    _write(tmp_path, "2026-12-01", "unified", [_group("jp", 5, 20, 1, 1, {"vix": 3})])
    _write(tmp_path, "2026-12-02", "challenger", [_group("jp", 5, 8, 0, 0, {"a": 1})])


def test_rows_ordered_and_hand_counted(tmp_path):
    _fill_two_days(tmp_path)
    df = load_run_stats_trend(str(tmp_path))
    assert list(df.columns) == TREND_COLUMNS
    keys = list(zip(df["date"], df["label"], df["market"], df["horizon"]))
    assert keys == [
        ("2026-12-01", "unified", "jp", 5),
        ("2026-12-01", "unified_all", "jp", 5),
        ("2026-12-02", "challenger", "jp", 5),
        ("2026-12-02", "unified", "jp", 5),
        ("2026-12-02", "unified", "us", 5),
    ]
    # (1+1)/20, (0+2)/10, 0/8, (5+0)/50, (3+1)/40
    assert list(df["clip_share"]) == [0.1, 0.2, 0.0, 0.1, 0.1]
    # us は rsi と atr が同じ 2 なので名前の順で atr。filled_features が空なら null
    tops = [None if not isinstance(v, str) else v for v in df["top_filled_feature"]]
    assert tops == ["vix", None, "a", "vix", "atr"]
    assert df["top_filled_feature"].isna().tolist() == [False, True, False, False, False]
    assert list(df["fill_total"]) == [3, 0, 1, 5, 4]


def test_label_filter(tmp_path):
    _fill_two_days(tmp_path)
    df = load_run_stats_trend(str(tmp_path), label="unified")
    assert set(df["label"]) == {"unified"}
    assert len(df) == 3


def test_skips_bad_files_and_zero_total_is_null(tmp_path):
    _write(tmp_path, "2026-12-01", "unified", [_group("jp", 5, 0, 0, 0, {})])
    (tmp_path / "2026-12-01.json").write_text(json.dumps({"groups": []}), encoding="utf-8")
    (tmp_path / "note_unified.json").write_text("{}", encoding="utf-8")
    (tmp_path / "2026-12-02_unified.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "2026-12-03_unified.json").write_text("[1, 2]", encoding="utf-8")
    df = load_run_stats_trend(str(tmp_path))
    assert len(df) == 1
    assert df.loc[0, "total"] == 0
    assert math.isnan(df.loc[0, "clip_share"])
    assert "| 2026-12-01 | unified | jp | 5 | 0 | 0 | 0 | null |" in format_run_stats_markdown(df)


def test_top_filled_feature_tie_and_empty():
    assert top_filled_feature({"b": 3, "a": 3, "c": 1}) == "a"
    assert top_filled_feature({}) is None
    assert top_filled_feature(None) is None


def test_cli_tail_and_csv(tmp_path, monkeypatch, capsys):
    import run_prediction_run_stats_trend as cli

    _fill_two_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x.py", "--dir", str(tmp_path), "--label", "unified"])
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-12-01 | unified |" in text and "unified_all" not in text

    out = tmp_path / "out.csv"
    argv = ["x.py", "--dir", str(tmp_path), "--tail", "1", "--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(TREND_COLUMNS)
    assert len(lines) == 4
    assert all(line.startswith("2026-12-02,") for line in lines[1:])


def test_cli_empty_dir(tmp_path, monkeypatch, capsys):
    import run_prediction_run_stats_trend as cli

    monkeypatch.setattr(sys, "argv", ["x.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out.strip() == "データなし"
