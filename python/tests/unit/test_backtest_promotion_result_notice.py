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
