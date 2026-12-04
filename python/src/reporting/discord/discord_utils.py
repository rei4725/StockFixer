"""
Discord通知ユーティリティ

Webhookを使用したDiscord通知機能
"""

import logging
from typing import Optional, Sequence

from config.feature_flags import flags
from src.domain.ports import PredictionResultRepository
from src.reporting.discord.discord_formatters import (
    PREDICTED_CHANGE_HIDDEN_NOTE,
    build_prediction_list,
    get_market_emoji,
)
from src.reporting.discord.discord_notification_specs import (
    COLOR_INFO,
    DAILY_PIPELINE_COMPLETION,
    DAILY_PIPELINE_ERROR,
    DAILY_SETTLE_COMPLETION,
    DB_BACKUP_COMPLETION,
    DB_BACKUP_ERROR,
    DB_MAINTENANCE_COMPLETION,
    DB_MAINTENANCE_ERROR,
    get_daily_order_spec,
)
from src.reporting.discord.discord_text import DISCORD_DATETIME_FORMAT, DISCORD_MINUTE_FORMAT
from src.reporting.discord.notifications_drift import (  # noqa: F401  # re-export（#497 第3弾）
    send_accuracy_summary,
    send_correlation_alert,
    send_drift_alert,
    send_drift_retrain_notification,
    send_hit_rate_drift_alert,
    send_miss_analysis_summary,
)
from src.reporting.discord.notifications_features import (  # noqa: F401  # re-export（#1932）
    send_feature_suggestion_notification,
    send_shap_batch_summary,
    send_shap_notification,
)
from src.reporting.discord.notifications_model import (  # noqa: F401  # re-export（#497 第4弾）
    send_allocation_rebalance_report,
    send_factory_completion,
    send_factory_failure,
    send_optimization_completion,
    send_optimization_failure,
    send_promotion_result,
    send_shadow_evaluation_notification,
    send_strategy_promotion_detected,
)
from src.reporting.discord.notifications_report import (  # noqa: F401  # re-export（#497 第2弾）
    _DISCORD_FIELD_VALUE_MAX,
    send_monthly_report_notification,
    send_walk_forward_report_completion,
    send_walk_forward_report_failure,
    send_weekly_report,
    send_weekly_training_completion,
)
from src.reporting.discord.notifications_rule import (  # noqa: F401  # re-export（#1914）
    send_rule_daily_signals,
)
from src.reporting.discord.trade_details import TradeLine, safe_trade_detail_field
from src.reporting.discord.webhook_sender import (  # noqa: F401  # re-export + ドメイン関数の送信基盤
    _get_webhook_url,
    _post_webhook,
    send_status_fields,
    send_status_notification,
    send_text_file_chunked,
    send_webhook_file,
    send_webhook_notification,
    send_webhook_text,
    send_webhook_text_chunked,
)
from src.reporting.query_service import get_latest_market_prediction_snapshots
from src.utils.db.symbol_master import symbol_label, symbol_name_suffix
from src.utils.japan_time import format_jst, format_jst_from_iso

logger = logging.getLogger(__name__)


def _jst_time_field() -> dict:
    """完了・手入れの知らせに付ける時刻の欄（JST）の辞書を返す。"""
    return {"name": "🕐 時刻", "value": format_jst(fmt=DISCORD_DATETIME_FORMAT), "inline": True}


def send_daily_pipeline_completion(
    data_count: Optional[int] = None,
    prediction_markets: Optional[list] = None,
    include_forecast: bool = True,
    *,
    predictions: PredictionResultRepository,
) -> bool:
    """
    日次パイプライン完了通知（完了メッセージ + 予測結果テーブル）

    Args:
        data_count: 取得したデータ件数
        prediction_markets: 予測対象マーケット
        include_forecast: 予測結果テーブルを含めるかどうか
        predictions: 予測結果の読み取り元（合成ルートが必ず渡す）

    Returns:
        成功時True、失敗時False
    """
    # 1. 完了メッセージを embed fields（2カラムグリッド）で送信
    fields: list[dict] = [
        _jst_time_field(),
    ]
    if data_count is not None:
        fields.append({"name": "📊 取得データ", "value": f"{data_count:,} 件", "inline": True})
    if prediction_markets:
        markets_str = " ".join(f"{get_market_emoji(m)}{m.upper()}" for m in prediction_markets)
        fields.append({"name": "🌐 予測市場", "value": markets_str, "inline": True})

    success = send_status_fields(DAILY_PIPELINE_COMPLETION, fields)

    # 2. 予測結果をマーケット単位の「リスト型」embed で送信
    if include_forecast:
        try:
            latest_ts, snapshots = get_latest_market_prediction_snapshots(predictions=predictions)
            if latest_ts and snapshots:
                ts_label = latest_ts[:16] if len(latest_ts) >= 16 else latest_ts
                for snapshot in snapshots:
                    _send_prediction_snapshot(snapshot, ts_label)
        except Exception as e:
            logger.error("予測結果送信失敗: %s", e, exc_info=True)

    return success


def _send_prediction_snapshot(snapshot, ts_label: str) -> None:
    """1マーケット分の予測（上位/下位）をリスト型 embed で送信する。"""
    parts: list[str] = []
    if snapshot.top_results:
        parts.append("📈 **上位**")
        parts.extend(build_prediction_list(snapshot.top_results, max_n=10))
    if snapshot.worst_results:
        if parts:
            parts.append("")
        parts.append("📉 **下位**")
        parts.extend(build_prediction_list(snapshot.worst_results, max_n=10))

    if not parts:
        return
    if not flags.SHOW_PREDICTED_CHANGE:
        parts.extend(["", PREDICTED_CHANGE_HIDDEN_NOTE])

    emoji = get_market_emoji(snapshot.market)
    title = f"{emoji} {snapshot.market.upper()} 予測 — {ts_label}"
    send_webhook_notification(title, "\n".join(parts), color=COLOR_INFO)


def send_daily_pipeline_error(error_message: str) -> bool:
    """
    日次パイプラインエラー通知

    Args:
        error_message: エラーメッセージ

    Returns:
        成功時True、失敗時False
    """
    fields: list[dict] = [
        _jst_time_field(),
        {"name": "❌ エラー", "value": error_message, "inline": False},
    ]

    return send_status_fields(DAILY_PIPELINE_ERROR, fields)


def send_daily_order_completion(
    buy_orders: int,
    sell_orders: int,
    mode: str = "paper",
    trading_stopped: bool = False,
    stop_reason: Optional[str] = None,
    daily_loss: Optional[float] = None,
    daily_loss_limit: Optional[float] = None,
    errors: int = 0,
    sl_tp_unevaluable_symbols: Optional[list[str]] = None,
    details: Optional[Sequence[TradeLine]] = None,
    skipped: int = 0,
    skip_reasons: Optional[dict[str, int]] = None,
    params_default_holdings: int = 0,
    params_gate_stopped: bool = False,
) -> bool:
    """
    自動発注完了通知を Discord Webhook に送信する。

    Args:
        buy_orders: 買い注文数
        sell_orders: 売り注文数
        mode: 実行モード（paper / live）
        trading_stopped: リスクガードにより停止中かどうか
        stop_reason: 停止理由
        daily_loss: 当日損失額
        daily_loss_limit: 当日損失上限額
        errors: 例外で出せなかった注文の数（SL/TP の売りを含む）。params の門と
            既定の線の保有は含めない（#2570）
        sl_tp_unevaluable_symbols: 現在値が取れず SL/TP を評価できなかった保有の銘柄
        details: 出した注文の1件ごとの明細（#1876）。作れなければ件数だけで出す
        skipped: 飛ばした候補の数（#2113）。0 なら理由ごとの数の和を使う
        skip_reasons: 飛ばした理由ごとの数（#2113）。無い・空なら欄を出さない
        params_default_holdings: SL/TP を既定の損切りの線で判定した保有の数（#2570）
        params_gate_stopped: optimal_params.json が読めず新規を止めたか（#2570）

    Returns:
        成功時 True、失敗時 False
    """
    spec = get_daily_order_spec(trading_stopped=trading_stopped)
    fields: list[dict] = [
        _jst_time_field(),
        {"name": "⚙️ モード", "value": mode, "inline": True},
        {"name": "🟢 買い注文", "value": f"{buy_orders:,} 件", "inline": True},
        {"name": "🔴 売り注文", "value": f"{sell_orders:,} 件", "inline": True},
        {"name": "⚠️ 注文エラー", "value": f"{errors:,} 件", "inline": True},
    ]
    detail_field = safe_trade_detail_field(details)
    if detail_field:
        fields.append(detail_field)
    if sl_tp_unevaluable_symbols:
        # 損失の止めが判定されなかった保有を平常に見せない（#1296）
        fields.append(
            {
                "name": "⚠️ SL/TP 評価できず",
                "value": f"{len(sl_tp_unevaluable_symbols):,} 件: "
                + ", ".join(symbol_label("jp", s) for s in sl_tp_unevaluable_symbols),
                "inline": False,
            }
        )
    if params_gate_stopped or params_default_holdings:
        # 注文の失敗と分けて出す（#2570）
        parts = []
        if params_default_holdings:
            parts.append(f"SL/TP を既定の損切りの線で判定した保有 {params_default_holdings:,} 件")
        if params_gate_stopped:
            parts.append("新規を止めた")
        fields.append(
            {
                "name": "⚠️ optimal_params.json が読めない",
                "value": "、".join(parts),
                "inline": False,
            }
        )
    if skip_reasons:
        # 買い0件の日に、止まった理由を知らせだけで見分けられるようにする（#2113）
        ranked = sorted(skip_reasons.items(), key=lambda kv: kv[1], reverse=True)
        total = skipped or sum(skip_reasons.values())
        fields.append(
            {
                "name": "⏭️ 飛ばした候補",
                "value": f"{total:,} 件: " + " / ".join(f"{k}={v:,}" for k, v in ranked),
                "inline": False,
            }
        )
    if trading_stopped:
        fields.append(
            {
                "name": "⛔ 停止理由",
                "value": stop_reason or "リスクガードにより停止",
                "inline": False,
            }
        )
        if daily_loss is not None and daily_loss_limit is not None:
            fields.append(
                {
                    "name": "💰 当日損失",
                    "value": f"{daily_loss:,.0f} 円 / 上限: {daily_loss_limit:,.0f} 円",
                    "inline": True,
                }
            )
    return send_status_fields(spec, fields)


def send_daily_settle_completion(
    settled_count: int, details: Optional[Sequence[TradeLine]] = None
) -> bool:
    """
    ペーパートレード約定処理完了通知を Discord Webhook に送信する。

    Args:
        settled_count: 約定処理した注文数
        details: 約定の1件ごとの明細（#1876）。作れなければ件数だけで出す

    Returns:
        成功時 True、失敗時 False
    """
    fields: list[dict] = [
        _jst_time_field(),
        {"name": "📊 約定件数", "value": f"{settled_count:,} 件", "inline": True},
    ]
    detail_field = safe_trade_detail_field(details)
    if detail_field:
        fields.append(detail_field)
    return send_status_fields(DAILY_SETTLE_COMPLETION, fields)


def send_paper_trade_position_report(positions: list[dict], summary: dict) -> bool:
    """
    ペーパートレードのポジション・損益レポートを Discord Webhook に送信する。

    Args:
        positions: PaperBroker.get_positions() の戻り値
                   [{"symbol", "qty", "avg_price", "current_price", "unrealized_pnl"}, ...]
        summary: PaperBroker.get_pnl_summary() の戻り値
                 {"realized_pnl", "unrealized_pnl", "total_pnl", "balance",
                  "initial_balance", "trade_count", "started_at"}

    Returns:
        成功時 True、失敗時 False
    """
    now_str = format_jst(fmt=DISCORD_DATETIME_FORMAT)

    # ── ポジション一覧 ──────────────────────────────────
    if positions:
        lines = ["**銘柄         | 保有数 |  平均取得  |  現在値  |  含み損益**"]
        lines.append("─" * 56)
        for p in positions:
            sym = p["symbol"].ljust(8)
            qty = str(p["qty"]).rjust(5)
            avg = f"{p['avg_price']:,.0f}".rjust(8)
            cur = f"{p['current_price']:,.0f}".rjust(8)
            pnl = p["unrealized_pnl"]
            pnl_str = f"{pnl:+,.0f}".rjust(10)
            icon = "📈" if pnl >= 0 else "📉"
            name = symbol_name_suffix(None, p["symbol"])
            lines.append(f"`{sym}` | {qty}株 | {avg}円 | {cur}円 | {pnl_str}円 {icon}{name}")
        position_block = "\n".join(lines)
    else:
        position_block = "現在保有中のポジションはありません。"

    # ── 通算損益サマリー ────────────────────────────────
    realized = summary["realized_pnl"]
    unrealized = summary["unrealized_pnl"]
    total = summary["total_pnl"]
    balance = summary["balance"]
    initial = summary["initial_balance"]
    trade_count = summary["trade_count"]
    started_at = summary["started_at"] or "-"

    total_icon = "📈" if total >= 0 else "📉"
    if initial is None:
        # 入金の表が読めない回は元手が分からないため率を出さない（#2416）
        rate_text = "率は入金の表が読めず出さない"
    else:
        rate_text = f"{(total / initial * 100) if initial else 0.0:+.2f}%"

    summary_lines = [
        f"**[ペーパートレード損益レポート] {now_str}**",
        "",
        "**ポジション一覧**",
        position_block,
        "",
        "**通算損益サマリー**",
        f"• 実現損益　　: `{realized:+,.0f}円`",
        f"• 含み損益　　: `{unrealized:+,.0f}円`",
        f"• 通算損益　　: `{total:+,.0f}円` {total_icon}  ({rate_text})",
        f"• 現在残高　　: `{balance:,.0f}円`",
        f"• 取引回数　　: `{trade_count}回`",
        f"• 運用開始日　: `{format_jst_from_iso(started_at, fallback='-')}`",
    ]
    return send_webhook_text_chunked("\n".join(summary_lines), preserve_lines=False)


def send_watchlist_update_report(diffs) -> bool:
    """
    ウォッチリスト更新結果を Discord Webhook に送信する。

    変更が1件もない場合は何も送信しない。

    Args:
        diffs: WatchlistDiff のリスト

    Returns:
        成功時 True、失敗時 False（送信不要な場合も True）
    """
    changed = [
        d
        for d in diffs
        if d.has_changes or d.removed_unverified or getattr(d, "fetch_failed", False)
    ]
    if not changed:
        logger.info("ウォッチリスト変更なし。Discord通知をスキップします。")
        return True

    lines = [f"🔄 **ウォッチリスト更新** — {format_jst(fmt=DISCORD_MINUTE_FORMAT)}"]
    lines.append("━" * 28)

    for diff in diffs:
        emoji = get_market_emoji(diff.market)
        lines.append(f"\n{emoji} **{diff.market.upper()}**")

        if getattr(diff, "fetch_failed", False):
            lines.append(
                "🚨 指数構成銘柄の取得失敗のため更新をスキップしました"
                "（上場廃止銘柄が残り続けます。要調査）"
            )
            continue

        if diff.added:
            syms = ", ".join(f"`{s}`{symbol_name_suffix(diff.market, s)}" for s in diff.added)
            lines.append(f"➕ 追加 ({len(diff.added)}銘柄): {syms}")

        if diff.removed:
            syms = ", ".join(f"`{s}`{symbol_name_suffix(diff.market, s)}" for s in diff.removed)
            lines.append(f"➖ 削除 ({len(diff.removed)}銘柄): {syms}")

        if diff.removed_unverified:
            syms = ", ".join(
                f"`{s}`{symbol_name_suffix(diff.market, s)}" for s in diff.removed_unverified
            )
            lines.append(
                f"⚠️ 指数除外・取引可能のため保留 ({len(diff.removed_unverified)}銘柄): {syms}"
            )

        if diff.capped:
            lines.append("🛑 安全弁発動: 削除上限（10%）に達したため一部保留")

        total_after = len(diff.kept) + len(diff.added)
        lines.append(f"📋 合計: {total_after}銘柄")

    return send_webhook_text_chunked("\n".join(lines), preserve_lines=False)


def send_db_maintenance_completion(
    elapsed_seconds: float,
    size_before_mb: float,
    size_after_mb: float,
    error: Optional[str] = None,
    deleted_rows: Optional[dict[str, int]] = None,
    vacuumed: Optional[bool] = None,
) -> bool:
    """
    DB メンテナンス（CHECKPOINT / VACUUM）完了通知を Discord に送信する。

    Args:
        elapsed_seconds: 処理時間（秒）
        size_before_mb: 実行前 DB ファイルサイズ（MB）
        size_after_mb: 実行後 DB ファイルサイズ（MB）
        error: エラーメッセージ（None なら成功）
        deleted_rows: retention のテーブルごとの削除行数（None なら欄を出さない。#2490）
        vacuumed: VACUUM を流したか（None なら欄を出さない。#2490）

    Returns:
        成功時 True、失敗時 False
    """
    if error:
        spec = DB_MAINTENANCE_ERROR
        fields: list[dict] = [
            _jst_time_field(),
            {"name": "❌ エラー", "value": error, "inline": False},
        ]
    else:
        spec = DB_MAINTENANCE_COMPLETION
        diff_mb = size_after_mb - size_before_mb
        fields = [
            _jst_time_field(),
            {"name": "⏱ 処理時間", "value": f"{elapsed_seconds:.1f} 秒", "inline": True},
            {
                "name": "💾 DBサイズ",
                "value": f"{size_before_mb:,.2f} MB → {size_after_mb:,.2f} MB ({diff_mb:+,.2f} MB)",
                "inline": False,
            },
        ]
        if deleted_rows is not None:
            lines = [f"合計 {sum(deleted_rows.values()):,} 行"]
            lines += [f"{table}: {rows:,} 行" for table, rows in deleted_rows.items()]
            fields.append({"name": "🧹 retention 削除", "value": "\n".join(lines), "inline": False})
        if vacuumed is not None:
            vacuum_text = "実行した" if vacuumed else "実行せず"
            fields.append({"name": "🧽 VACUUM", "value": vacuum_text, "inline": True})
    return send_status_fields(spec, fields)


def send_backup_completion(
    backup_path: str,
    size_mb: float,
    elapsed_seconds: float,
    pruned_count: int,
    error: Optional[str] = None,
) -> bool:
    """
    DB バックアップ完了通知を Discord に送信する。

    Args:
        backup_path: バックアップ先ファイルパス
        size_mb: バックアップファイルサイズ（MB）
        elapsed_seconds: 処理時間（秒）
        pruned_count: 削除した旧世代数
        error: エラーメッセージ（None なら成功）

    Returns:
        成功時 True、失敗時 False
    """
    if error:
        spec = DB_BACKUP_ERROR
        fields: list[dict] = [
            _jst_time_field(),
            {"name": "❌ エラー", "value": error, "inline": False},
        ]
    else:
        spec = DB_BACKUP_COMPLETION
        fields = [
            _jst_time_field(),
            {"name": "⏱ 処理時間", "value": f"{elapsed_seconds:.1f} 秒", "inline": True},
            {"name": "💾 サイズ", "value": f"{size_mb:,.2f} MB", "inline": True},
            {"name": "🗑 削除世代", "value": f"{pruned_count:,} 件", "inline": True},
            {"name": "📁 保存先", "value": backup_path, "inline": False},
        ]
    return send_status_fields(spec, fields)


# ---------------------------------------------------------------------------
# ルールベーストレーディング通知
# ---------------------------------------------------------------------------


def send_rule_evaluation_completion(
    evaluated: int,
    effective: int,
    skipped: int,
    market: str,
    errors: int = 0,
    symbol_errors: Optional[int] = None,
    other_errors: Optional[int] = None,
    failed_symbols: Optional[Sequence[str]] = None,
) -> bool:
    """週次ルール評価完了通知を Discord に送信する。

    symbol_errors を渡したときは「評価失敗: N 銘柄」を銘柄の失敗の数だけにし、
    銘柄でない失敗（保有の読み込み・外の行の削除）は別の行に出す。failed_symbols が
    あれば、行が前の週のまま残る銘柄の欄を足す（#2509）。渡さなければ今までの行のまま。
    """
    now = format_jst(fmt="%Y/%m/%d %H:%M JST")
    lines = [
        f"**[ルール評価完了] {now}**",
        f"マーケット: {market}",
        f"評価銘柄数: {evaluated}",
        f"有効ルール発見: {effective} 銘柄",
        f"スキップ (有効ルールなし): {skipped} 銘柄",
    ]
    failed_count = errors if symbol_errors is None else symbol_errors
    if failed_count > 0:
        lines.append(f"❌ 評価失敗: {failed_count} 銘柄（最優秀ルールの表が古いか欠けている）")
    if failed_symbols:
        block = "\n".join(f"- {line}" for line in failed_symbols)
        lines.append("失敗した銘柄:")
        lines.append(block[:_DISCORD_FIELD_VALUE_MAX])
    if other_errors:
        lines.append(f"❌ 銘柄でない失敗: {other_errors} 件（保有の読み込みか外の行の削除）")
    return send_webhook_text("\n".join(lines))
