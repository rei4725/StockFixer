"""json_reports.tail_days_records が、寄せる前の2つの _tail_days と同じ記録を同じ順で返す（#3443）。"""

import pytest

from src.reporting.json_reports import tail_days_records


def _horizon_tail_days_before(records: list[tuple[str, dict]], tail: int) -> list[tuple[str, dict]]:
    """寄せる前の horizon_exit_symbol_days._tail_days の本文の写し。"""
    if tail <= 0:
        return []
    kept_dates = set(sorted({stem[:10] for stem, _ in records})[-tail:])
    return [r for r in records if r[0][:10] in kept_dates]


def _settle_tail_days_before(records: list[tuple[str, dict]], tail: int) -> list[tuple[str, dict]]:
    """寄せる前の settle_order_days._tail_days の本文の写し。"""
    if tail <= 0:
        return []
    kept_dates = set(sorted({date for date, _ in records})[-tail:])
    return [r for r in records if r[0] in kept_dates]


# 同じ日に2回ある並び（ホライズン決済の名前は日付の後に時刻が続く）
HORIZON_SAME_DAY = [
    ("2026-12-01_0850", {"n": 1}),
    ("2026-12-01_0900", {"n": 2}),
    ("2026-12-02_0850", {"n": 3}),
    ("2026-12-03_0850", {"n": 4}),
    ("2026-12-03_0900", {"n": 5}),
]
# 日の順が入れ替わった並び
HORIZON_SHUFFLED = [
    ("2026-12-03_0900", {"n": 1}),
    ("2026-12-01_0850", {"n": 2}),
    ("2026-12-03_0850", {"n": 3}),
    ("2026-12-02_0850", {"n": 4}),
    ("2026-12-01_0900", {"n": 5}),
]
SETTLE_SAME_DAY = [
    ("2026-12-01", {"n": 1}),
    ("2026-12-01", {"n": 2}),
    ("2026-12-02", {"n": 3}),
    ("2026-12-03", {"n": 4}),
    ("2026-12-03", {"n": 5}),
]
SETTLE_SHUFFLED = [
    ("2026-12-03", {"n": 1}),
    ("2026-12-01", {"n": 2}),
    ("2026-12-02", {"n": 3}),
    ("2026-12-03", {"n": 4}),
    ("2026-12-01", {"n": 5}),
]

TAILS = [0, -1, 1, 2, 3, 4, 10]


@pytest.mark.parametrize("records", [HORIZON_SAME_DAY, HORIZON_SHUFFLED, []])
@pytest.mark.parametrize("tail", TAILS)
def test_matches_horizon_tail_days_before(records: list[tuple[str, dict]], tail: int) -> None:
    got = tail_days_records(records, lambda r: r[0][:10], tail)
    assert got == _horizon_tail_days_before(records, tail)


@pytest.mark.parametrize("records", [SETTLE_SAME_DAY, SETTLE_SHUFFLED, []])
@pytest.mark.parametrize("tail", TAILS)
def test_matches_settle_tail_days_before(records: list[tuple[str, dict]], tail: int) -> None:
    got = tail_days_records(records, lambda r: r[0], tail)
    assert got == _settle_tail_days_before(records, tail)


def test_keeps_both_runs_of_same_day_in_original_order() -> None:
    got = tail_days_records(HORIZON_SHUFFLED, lambda r: r[0][:10], 1)
    assert [data["n"] for _, data in got] == [1, 3]


@pytest.mark.parametrize("tail", [0, -3])
def test_non_positive_tail_returns_empty(tail: int) -> None:
    assert tail_days_records(SETTLE_SAME_DAY, lambda r: r[0], tail) == []


def test_tail_larger_than_days_keeps_all() -> None:
    assert tail_days_records(SETTLE_SHUFFLED, lambda r: r[0], 10) == SETTLE_SHUFFLED
