"""週次ルール評価の記録の飛ばした銘柄を銘柄ごとにまとめる表（#3463）のテスト。"""

import json
import sys

from src.reporting.rule_evaluation_symbol_runs import (
    SYMBOL_RUNS_COLUMNS,
    build_rule_evaluation_symbol_runs,
    format_symbol_runs_csv,
    format_symbol_runs_markdown,
    load_rule_evaluation_symbol_runs,
)

_OLD_RUN = "2026-12-06_020249"
_RUN_1 = "2026-12-13_020249"
_RUN_2 = "2026-12-20_020249"

# 12-06: 名前の鍵が無い古い形（数だけ）。12-13・12-20: 名前の鍵がある形
_OLD = {"market": "jp", "evaluated": 249, "skipped": 40, "skipped_kept_sell_only": 1}
_NEW_1 = {
    "market": "jp",
    "skipped": 3,
    "skipped_deleted_symbols": ["1301", "1332"],
    "skipped_kept_sell_only_symbols": ["7203"],
}
_NEW_2 = {
    "market": "jp",
    "skipped": 2,
    "skipped_deleted_symbols": ["1301", "6758"],
    "skipped_kept_sell_only_symbols": [],
}


def _write(tmp_path) -> None:
    for run, data in ((_OLD_RUN, _OLD), (_RUN_1, _NEW_1), (_RUN_2, _NEW_2)):
        (tmp_path / f"{run}.json").write_text(json.dumps(data), encoding="utf-8")


def _rows(df) -> dict:
    return {
        (r["kind"], r["market"], r["symbol"]): (
            r["runs"],
            r["first_run"],
            r["last_run"],
            r["latest_streak"],
            r["recorded_runs"],
        )
        for _, r in df.iterrows()
    }


def test_runs_streak_and_recorded_runs_per_kind_market_symbol(tmp_path):
    _write(tmp_path)
    df = load_rule_evaluation_symbol_runs(str(tmp_path))

    assert list(df.columns) == SYMBOL_RUNS_COLUMNS
    assert len(df) == 4
    # 12-06 は名前の鍵が無いので、どの種類の回の数にも数えない（skipped が 40 でも）
    assert _rows(df) == {
        ("deleted", "jp", "1301"): (2, _RUN_1, _RUN_2, 2, 2),
        ("deleted", "jp", "1332"): (1, _RUN_1, _RUN_1, 0, 2),
        ("deleted", "jp", "6758"): (1, _RUN_2, _RUN_2, 1, 2),
        # 12-20 は空のリスト: 鍵はあったので回の数に数え、続けた回は 0 になる
        ("kept_sell_only", "jp", "7203"): (1, _RUN_1, _RUN_1, 0, 2),
    }
    assert list(df["kind"]) == ["deleted", "deleted", "deleted", "kept_sell_only"]


def test_old_records_only_give_empty_table():
    df = build_rule_evaluation_symbol_runs([(_OLD_RUN, _OLD)])
    assert df.empty and list(df.columns) == SYMBOL_RUNS_COLUMNS
    assert format_symbol_runs_markdown(df) == "データなし"


def test_non_list_values_are_not_counted_as_recorded():
    bad = {
        "market": "jp",
        "skipped_deleted_symbols": "1301",
        "skipped_kept_sell_only_symbols": None,
    }
    df = build_rule_evaluation_symbol_runs([(_RUN_1, bad), (_RUN_2, _NEW_2)])
    assert _rows(df) == {
        ("deleted", "jp", "1301"): (1, _RUN_2, _RUN_2, 1, 1),
        ("deleted", "jp", "6758"): (1, _RUN_2, _RUN_2, 1, 1),
    }


def test_duplicates_in_one_run_count_once_and_bad_entries_are_skipped():
    data = {"market": "jp", "skipped_deleted_symbols": ["1301", "1301", 5, "", None]}
    df = build_rule_evaluation_symbol_runs([(_RUN_1, data)])
    assert _rows(df) == {("deleted", "jp", "1301"): (1, _RUN_1, _RUN_1, 1, 1)}


def test_records_without_market_are_skipped_and_markets_are_counted_apart():
    no_market = {"skipped_deleted_symbols": ["1301"]}
    us = {"market": "us", "skipped_deleted_symbols": ["KVUE"]}
    df = build_rule_evaluation_symbol_runs(
        [("2026-12-13_010000", no_market), (_RUN_1, _NEW_1), ("2026-12-14_010000", us)]
    )
    rows = _rows(df)
    assert rows[("deleted", "us", "KVUE")] == (1, "2026-12-14_010000", "2026-12-14_010000", 1, 1)
    assert rows[("deleted", "jp", "1301")] == (1, _RUN_1, _RUN_1, 1, 1)


def test_bad_files_are_skipped(tmp_path):
    _write(tmp_path)
    (tmp_path / "2026-12-14_020249.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-12-15_020249.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps(_NEW_1), encoding="utf-8")

    df = load_rule_evaluation_symbol_runs(str(tmp_path))

    assert _rows(df)[("deleted", "jp", "1301")] == (2, _RUN_1, _RUN_2, 2, 2)
    assert len(df) == 4


def test_tail_limits_to_last_runs(tmp_path):
    _write(tmp_path)
    df = load_rule_evaluation_symbol_runs(str(tmp_path), tail=1)
    assert _rows(df) == {
        ("deleted", "jp", "1301"): (1, _RUN_2, _RUN_2, 1, 1),
        ("deleted", "jp", "6758"): (1, _RUN_2, _RUN_2, 1, 1),
    }
    assert load_rule_evaluation_symbol_runs(str(tmp_path), tail=0).empty


def test_formats():
    df = build_rule_evaluation_symbol_runs([(_RUN_1, _NEW_1)])
    csv_lines = format_symbol_runs_csv(df).splitlines()
    assert csv_lines[0].split(",") == SYMBOL_RUNS_COLUMNS
    assert csv_lines[1] == f"deleted,jp,1301,1,{_RUN_1},{_RUN_1},1,1"
    assert f"| kept_sell_only | jp | 7203 | 1 | {_RUN_1} | {_RUN_1} | 1 | 1 |" in (
        format_symbol_runs_markdown(df)
    )


def test_cli_markdown_csv_and_tail(tmp_path, monkeypatch, capsys):
    import run_rule_evaluation_symbol_runs as cli

    _write(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_rule_evaluation_symbol_runs.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert f"| deleted | jp | 1301 | 2 | {_RUN_1} | {_RUN_2} | 2 | 2 |" in text
    assert text.endswith("\n")

    out = tmp_path / "out" / "symbols.csv"
    out.parent.mkdir()
    argv = ["run_rule_evaluation_symbol_runs.py", "--dir", str(tmp_path)]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == SYMBOL_RUNS_COLUMNS
    assert f"deleted,jp,1301,2,{_RUN_1},{_RUN_2},2,2" in lines
    assert len(lines) == 5

    argv = ["run_rule_evaluation_symbol_runs.py", "--dir", str(tmp_path)]
    argv += ["--format", "csv", "--tail", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[1:] == [
        f"deleted,jp,1301,1,{_RUN_2},{_RUN_2},1,1",
        f"deleted,jp,6758,1,{_RUN_2},{_RUN_2},1,1",
    ]
