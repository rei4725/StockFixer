"""
Discord通知: DB の手入れ（メンテナンス・バックアップ）

discord_utils.py から分けた（#2606）。discord_utils から re-export する。
"""

from typing import Optional

from src.reporting.discord.discord_notification_specs import (
    DB_BACKUP_COMPLETION,
    DB_BACKUP_ERROR,
    DB_MAINTENANCE_COMPLETION,
    DB_MAINTENANCE_ERROR,
)
from src.reporting.discord.discord_text import DISCORD_DATETIME_FORMAT
from src.reporting.discord.webhook_sender import send_status_fields
from src.utils.japan_time import format_jst


def _time_field() -> dict:
    """時刻の欄（JST）。discord_utils._jst_time_field と同じ辞書を返す。"""
    return {"name": "🕐 時刻", "value": format_jst(fmt=DISCORD_DATETIME_FORMAT), "inline": True}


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
            _time_field(),
            {"name": "❌ エラー", "value": error, "inline": False},
        ]
    else:
        spec = DB_MAINTENANCE_COMPLETION
        diff_mb = size_after_mb - size_before_mb
        fields = [
            _time_field(),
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
            _time_field(),
            {"name": "❌ エラー", "value": error, "inline": False},
        ]
    else:
        spec = DB_BACKUP_COMPLETION
        fields = [
            _time_field(),
            {"name": "⏱ 処理時間", "value": f"{elapsed_seconds:.1f} 秒", "inline": True},
            {"name": "💾 サイズ", "value": f"{size_mb:,.2f} MB", "inline": True},
            {"name": "🗑 削除世代", "value": f"{pruned_count:,} 件", "inline": True},
            {"name": "📁 保存先", "value": backup_path, "inline": False},
        ]
    return send_status_fields(spec, fields)
