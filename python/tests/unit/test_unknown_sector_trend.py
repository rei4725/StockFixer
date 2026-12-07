"""unknown_sector_trend のテスト（#2805）。期待値は偽の入力から手で数えた値。"""

import json

import pytest

from src.reporting.unknown_sector_trend import (
    TREND_COLUMNS,
    build_unknown_sector_trend,
    load_unknown_sector_trend,
)


def _write(tmp_path, day, models):
    (tmp_path / f"{day}.json").write_text(
        json.dumps({"date": day, "models": models}), encoding="utf-8"
    )


@pytest.fixture
def accuracy_dir(tmp_path):
    # 鍵の無い古い日: 行を作らず、鍵のある日にも数えない
    _write(tmp_path, "2026-12-05", {"production": {"1d": {"n_scored": 3}}})
    # 1日目: 1570 と FISV。形の違う要素2つ（文字列・symbol 無し）は飛ばす。challenger は空のリスト
    _write(
        tmp_path,
        "2026-12-06",
        {
            "production": {
                "1d": {
                    "unknown_sector_symbols": [
                        {"market": "jp", "symbol": "1570"},
                        {"market": "us", "symbol": "FISV"},
                        "bad",
                        {"market": "jp"},
                    ]
                }
            },
            "challenger": {"1d": {"unknown_sector_symbols": []}},
        },
    )
    # 2日目: 1570 だけ続く。challenger にも 1570
    _write(
        tmp_path,
        "2026-12-07",
        {
            "production": {"1d": {"unknown_sector_symbols": [{"market": "jp", "symbol": "1570"}]}},
            "challenger": {"1d": {"unknown_sector_symbols": [{"market": "jp", "symbol": "1570"}]}},
        },
    )
    return tmp_path


def test_counts_days_and_first_last(accuracy_dir):
    df = load_unknown_sector_trend(str(accuracy_dir))

    assert list(df.columns) == TREND_COLUMNS
    rows = df.to_dict("records")
    assert rows == [
        {
            "model": "production",
            "horizon": "1d",
            "market": "jp",
            "symbol": "1570",
            "n_days": 2,
            "first_date": "2026-12-06",
            "last_date": "2026-12-07",
            "n_key_days": 2,
        },
        {
            "model": "challenger",
            "horizon": "1d",
            "market": "jp",
            "symbol": "1570",
            "n_days": 1,
            "first_date": "2026-12-07",
            "last_date": "2026-12-07",
            "n_key_days": 2,
        },
        {
            "model": "production",
            "horizon": "1d",
            "market": "us",
            "symbol": "FISV",
            "n_days": 1,
            "first_date": "2026-12-06",
            "last_date": "2026-12-06",
            "n_key_days": 2,
        },
    ]


def test_same_symbol_twice_in_a_day_counts_one_day():
    reports = [
        {
            "date": "2026-12-07",
            "models": {
                "production": {
                    "5d": {
                        "unknown_sector_symbols": [
                            {"market": "us", "symbol": "FISV"},
                            {"market": "us", "symbol": "FISV"},
                        ]
                    }
                }
            },
        }
    ]
    df = build_unknown_sector_trend(reports)

    assert len(df) == 1
    assert df.loc[0, "n_days"] == 1
    assert df.loc[0, "n_key_days"] == 1


def test_report_without_models_is_skipped():
    df = build_unknown_sector_trend([{"date": "2026-12-07"}])

    assert df.empty
    assert list(df.columns) == TREND_COLUMNS


def test_empty_dir_gives_empty_table(tmp_path):
    df = load_unknown_sector_trend(str(tmp_path))

    assert df.empty
    assert list(df.columns) == TREND_COLUMNS
