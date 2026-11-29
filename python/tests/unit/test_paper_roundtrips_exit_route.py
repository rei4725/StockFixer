"""紙の往復に出た道を持たせ、道別のまとめで出た道が同じ往復と違う往復を分けるテスト（#2267）"""

from datetime import datetime

import pandas as pd
import pytest
import run_paper_roundtrips

from src.reporting.paper_roundtrips import (
    ROUTE_PREDICTION,
    ROUTE_RULE,
    build_roundtrips,
    summarize_roundtrips,
)

_COLUMNS = ["order_id", "symbol", "side", "qty", "fill_price", "created_at", "filled_at"]


def _df(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=_COLUMNS)


def test_prediction_buy_closed_by_rule_sell_is_cross_exit():
    # 7453 の形: 8:50 JST（23 時台 UTC）に予想の道で買い、16:31 JST（7 時台 UTC）にルールの道で売る
    df = _df(
        [
            ("b1", "7453", 1, 100, 4909.0, datetime(2026, 11, 17, 23, 50), datetime(2026, 11, 18)),
            ("s1", "7453", 2, 100, 4950.0, datetime(2026, 11, 18, 7, 31), datetime(2026, 11, 19)),
        ]
    )
    trips, _, _ = build_roundtrips(df)
    assert [(t.route, t.exit_route) for t in trips] == [(ROUTE_PREDICTION, ROUTE_RULE)]
    g = summarize_roundtrips(trips).by_route[0]
    assert g.route == ROUTE_PREDICTION
    assert g.cross_exit_trips == 1
    assert g.cross_exit_pnl == pytest.approx(4100.0)
    assert g.same_exit_trips == 0
    assert g.same_exit_pnl == 0.0


def _same_route_orders() -> pd.DataFrame:
    return _df(
        [
            # 予想の道で買って予想の道で売る（勝ちと負け）
            ("b1", "A", 1, 10, 100.0, datetime(2026, 9, 1, 23, 50), datetime(2026, 9, 2)),
            ("s1", "A", 2, 10, 120.0, datetime(2026, 9, 3, 23, 50), datetime(2026, 9, 4)),
            ("b2", "A", 1, 10, 100.0, datetime(2026, 9, 7, 23, 50), datetime(2026, 9, 8)),
            ("s2", "A", 2, 10, 95.0, datetime(2026, 9, 9, 23, 50), datetime(2026, 9, 10)),
            # ルールの道で買ってルールの道で売る（勝ち）
            ("b3", "B", 1, 5, 200.0, datetime(2026, 9, 1, 7, 30), datetime(2026, 9, 2)),
            ("s3", "B", 2, 5, 230.0, datetime(2026, 9, 4, 7, 30), datetime(2026, 9, 5)),
        ]
    )


def test_same_route_orders_have_no_cross_exit_and_keep_by_route_numbers():
    trips, _, _ = build_roundtrips(_same_route_orders())
    summary = summarize_roundtrips(trips)
    got = {g.route: g for g in summary.by_route}
    pred, rule = got[ROUTE_PREDICTION], got[ROUTE_RULE]
    # 直す前と同じ数字（手で計算した値）
    assert (pred.trips, pred.wins) == (2, 1)
    assert pred.pnl == pytest.approx(150.0)
    assert pred.profit_factor == pytest.approx(200.0 / 50.0)
    assert (rule.trips, rule.wins) == (1, 1)
    assert rule.pnl == pytest.approx(150.0)
    assert rule.profit_factor is None
    for g in summary.by_route:
        assert g.cross_exit_trips == 0
        assert g.cross_exit_pnl == 0.0
        assert g.same_exit_trips == g.trips
        assert g.same_exit_pnl == pytest.approx(g.pnl)


def test_one_sell_spanning_lots_of_two_routes_tags_each_lot():
    # ルールの道の買い 10 株と予想の道の買い 10 株を、予想の道の売り 15 株が FIFO で閉じる
    df = _df(
        [
            ("b1", "C", 1, 10, 100.0, datetime(2026, 10, 1, 7, 30), datetime(2026, 10, 2)),
            ("b2", "C", 1, 10, 110.0, datetime(2026, 10, 2, 23, 50), datetime(2026, 10, 3)),
            ("s1", "C", 2, 15, 120.0, datetime(2026, 10, 5, 23, 50), datetime(2026, 10, 6)),
        ]
    )
    trips, open_lots, _ = build_roundtrips(df)
    assert [(t.qty, t.route, t.exit_route) for t in trips] == [
        (10, ROUTE_RULE, ROUTE_PREDICTION),
        (5, ROUTE_PREDICTION, ROUTE_PREDICTION),
    ]
    assert [(lot.qty, lot.route) for lot in open_lots] == [(5, ROUTE_PREDICTION)]
    got = {g.route: g for g in summarize_roundtrips(trips).by_route}
    assert (got[ROUTE_RULE].cross_exit_trips, got[ROUTE_RULE].same_exit_trips) == (1, 0)
    assert got[ROUTE_RULE].cross_exit_pnl == pytest.approx(200.0)
    assert (got[ROUTE_PREDICTION].cross_exit_trips, got[ROUTE_PREDICTION].same_exit_trips) == (0, 1)
    assert got[ROUTE_PREDICTION].same_exit_pnl == pytest.approx(50.0)


def test_main_prints_exit_route_section_after_existing_sections(monkeypatch, capsys):
    df = _df(
        [
            ("b1", "P", 1, 10, 100.0, datetime(2026, 9, 1, 23, 50), datetime(2026, 9, 2)),
            ("s1", "P", 2, 10, 110.0, datetime(2026, 9, 3, 7, 30), datetime(2026, 9, 4)),
        ]
    )
    df.insert(1, "market", "jp")

    class _Con:
        def close(self):
            pass

    monkeypatch.setattr(run_paper_roundtrips, "get_readonly_connection", lambda: _Con())
    monkeypatch.setattr(run_paper_roundtrips, "load_paper_roundtrip_orders", lambda con: df)
    monkeypatch.setattr(run_paper_roundtrips, "_default_split_loader", lambda m, s: None)
    run_paper_roundtrips.main()
    out = capsys.readouterr().out
    assert out.index("=== 紙の往復 道と月 ===") < out.index("=== 紙の往復 道別 出た道 ===")
    section = out.split("=== 紙の往復 道別 出た道 ===")[1]
    line = next(x for x in section.splitlines() if x.strip().startswith(ROUTE_PREDICTION))
    assert "同じ道で出た 往復    0  損益              0" in line
    assert "違う道で出た 往復    1  損益            100" in line
