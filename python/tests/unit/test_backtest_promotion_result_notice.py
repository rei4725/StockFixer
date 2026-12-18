"""
夜間の仮の入れ替えの結果の知らせ send_backtest_promotion_result の欄のテスト

dry-run の欄・物差しの欠けの N/A と n=0・空の値の「-」と長い値の切り詰め・
reason が None の失敗の理由の欄を確かめる。Discord への送りは差し替える。
"""

from unittest.mock import MagicMock, patch

from src.reporting.discord import notifications_model as nm


def _sent(result: dict) -> tuple:
    send = MagicMock(return_value=True)
    with patch("src.reporting.discord.notifications_model.send_status_fields", send):
        assert nm.send_backtest_promotion_result(result) is True
    spec, fields = send.call_args[0][:2]
    return spec, fields


def _field(fields: list, name_part: str) -> dict:
    return next(f for f in fields if name_part in f["name"])


def test_dry_run_field_is_shown_when_dry_run():
    _, fields = _sent({"outcome": "lost", "version": "v1", "dry_run": True})
    names = [f["name"] for f in fields]
    assert names[:3] == ["🕐 時刻", "🔖 版", "🧪 dry-run"]
    dry = _field(fields, "dry-run")
    assert dry["value"] == "入れ替えない回"
    assert dry["inline"] is True


def test_dry_run_field_is_absent_when_not_dry_run():
    _, fields = _sent({"outcome": "lost", "version": "v1", "dry_run": False})
    assert not any("dry-run" in f["name"] for f in fields)
    assert not any(f["value"] == "入れ替えない回" for f in fields)


def test_missing_metrics_show_na_and_n_zero():
    result = {
        "outcome": "not_comparable",
        "version": "v1",
        "evaluation": {
            "production": {"hit_rate_minus_majority": "x", "mae": None},
            "path_check": {"compared": 0, "passed": False},
        },
    }
    _, fields = _sent(result)
    expected = "基準差 N/A / MAE N/A / 順位相関 N/A / 上げ率 N/A (n=0)"
    assert _field(fields, "候補")["value"] == expected
    assert _field(fields, "Production")["value"] == expected


def test_empty_value_becomes_dash():
    assert nm._bp_field("x", "")["value"] == "-"
    _, fields = _sent({"outcome": "skipped", "result_path": None})
    assert _field(fields, "JSON")["value"] == "-"


def test_long_value_is_cut_at_1000_chars():
    long_reason = "あ" * 1500
    _, fields = _sent({"outcome": "skipped", "reason": long_reason})
    value = _field(fields, "理由")["value"]
    assert len(value) == 1000
    assert value == long_reason[:1000]
    assert all(len(f["value"]) <= 1000 for f in fields)


def test_failed_without_reason_puts_error_in_reason_field():
    spec, fields = _sent(
        {"outcome": "failed", "version": "v1", "reason": None, "error": "RuntimeError: 空"}
    )
    assert "失敗" in spec.title
    value = _field(fields, "理由")["value"]
    assert value == "\nRuntimeError: 空"
    assert "None" not in value


def _vote_evaluation() -> dict:
    """20日の daily のうち、票に数える日は18日。外した2日はどちらも diff が正。"""
    days = [f"2026-11-{d:02d}" for d in range(1, 21)]
    skipped = {"2026-11-03", "2026-11-17"}
    win_days = {"2026-11-02", "2026-11-05", "2026-11-08", "2026-11-11", "2026-11-14", "2026-11-19"}
    daily = []
    for day in days:
        if day in skipped or day in win_days:
            diff: float | None = 0.01
        elif day == "2026-11-07":
            diff = None
        else:
            diff = -0.01
        daily.append({"date": day, "diff": diff})
    return {
        "daily": daily,
        "vote_dates": [d for d in days if d not in skipped],
        "vote_skipped": [
            {"date": d, "reason": "jp_holiday", "n_jp_symbols": 0} for d in sorted(skipped)
        ],
    }


def test_daily_wins_use_vote_dates_like_judge():
    from src.prediction.backtest_promotion.judge import judge_win

    evaluation = _vote_evaluation()
    vote_set = set(evaluation["vote_dates"])
    daily_diff = [
        0.0 if d["diff"] is None else d["diff"]
        for d in evaluation["daily"]
        if d["date"] in vote_set
    ]
    decision = judge_win({}, {}, daily_diff, 0)
    assert any("（6/18 日）" in r for r in decision.reasons)
    _, fields = _sent({"outcome": "lost", "version": "v1", "evaluation": evaluation})
    assert _field(fields, "日ごとの勝ち越し")["value"] == "6/18 日（票に数えない日: 2）"


def test_daily_wins_without_skipped_days_has_no_note():
    evaluation = _vote_evaluation()
    evaluation["vote_skipped"] = []
    evaluation["daily"] = [d for d in evaluation["daily"] if d["date"] in evaluation["vote_dates"]]
    _, fields = _sent({"outcome": "lost", "version": "v1", "evaluation": evaluation})
    assert _field(fields, "日ごとの勝ち越し")["value"] == "6/18 日"


def test_daily_wins_without_vote_dates_count_all_days():
    evaluation = _vote_evaluation()
    del evaluation["vote_dates"]
    del evaluation["vote_skipped"]
    _, fields = _sent({"outcome": "lost", "version": "v1", "evaluation": evaluation})
    assert _field(fields, "日ごとの勝ち越し")["value"] == "8/20 日"


# 20261202_220000.json の値。混ぜた rank_corr は正、判定の daily_rank_corr は負（#3555）
_CAND = {
    "hit_rate_minus_majority": -0.01,
    "mae": 0.02,
    "rank_corr": 0.242,
    "daily_rank_corr": -0.014,
    "predicted_up_rate": 0.5,
    "n_baseline": 100,
}
_PROD = {**_CAND, "rank_corr": 0.263, "daily_rank_corr": 0.011}


def _rank_value(text: str) -> str:
    return text.split("順位相関 ", 1)[1].split(" ", 1)[0]


def test_result_notice_rank_corr_is_daily_rank_corr():
    evaluation = {"candidate": _CAND, "production": _PROD, "path_check": {"passed": True}}
    _, fields = _sent({"outcome": "lost", "version": "v1", "evaluation": evaluation})
    assert _rank_value(_field(fields, "候補")["value"]) == "-0.0140"
    assert _rank_value(_field(fields, "Production")["value"]) == "0.0110"


def _sent_rollback(result: dict) -> list:
    send = MagicMock(return_value=True)
    with patch("src.reporting.discord.notifications_model.send_status_fields", send):
        assert nm.send_backtest_promotion_rollback(result) is True
    return send.call_args[0][1]


def test_rollback_notice_rank_corr_is_daily_rank_corr():
    watch = {
        "version": "v1",
        "live": _CAND,
        "old_production": {"old": _PROD},
        "compared_rows": 10,
        "triggered": [],
    }
    fields = _sent_rollback({"watch": watch})
    assert _rank_value(_field(fields, "実測")["value"]) == "-0.0140"
    assert _rank_value(_field(fields, "旧 production")["value"]) == "0.0110"


def test_rank_corr_without_daily_key_is_na():
    old = {k: v for k, v in _CAND.items() if k != "daily_rank_corr"}
    evaluation = {"candidate": old, "production": old, "path_check": {}}
    _, fields = _sent({"outcome": "lost", "version": "v1", "evaluation": evaluation})
    assert _rank_value(_field(fields, "候補")["value"]) == "N/A"
    fields = _sent_rollback({"watch": {"live": old, "old_production": {"old": old}}})
    assert _rank_value(_field(fields, "実測")["value"]) == "N/A"
    assert _rank_value(_field(fields, "旧 production")["value"]) == "N/A"
