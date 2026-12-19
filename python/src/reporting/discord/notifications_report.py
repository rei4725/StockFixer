"""
Discord レポート通知

週次パフォーマンス / 週次学習完了 / Walk-Forward / 月次レポートの通知関数群。
discord_utils.py の段階的分割（#497 第2弾）で抽出。送信基盤は webhook_sender に依存する。
"""

import logging
import math
from typing import Any, Optional

from config.settings import DRIFT_ALERT_THRESHOLD
from src.reporting.accuracy_mean import weighted_accuracy_mean
from src.reporting.discord.discord_notification_specs import (
    MONTHLY_REPORT_COMPLETION,
    WALK_FORWARD_REPORT_ERROR,
    WEEKLY_TRAINING_COMPLETION,
    get_walk_forward_report_spec,
)
from src.reporting.discord.discord_text import (
    DISCORD_DATE_FORMAT,
    DISCORD_EMBED_FIELD_VALUE_LIMIT,
    jst_time_field,
)
from src.reporting.discord.webhook_sender import (
    send_status_fields,
    send_text_file_chunked,
    send_webhook_text_chunked,
)
from src.reporting.drift_thresholds import WEEKLY_DELTA_MIN_SAMPLES
from src.reporting.json_reports import finite_number
from src.utils.db.symbol_master import symbol_name_suffix
from src.utils.japan_time import format_jst

logger = logging.getLogger(__name__)

_BASELINE_MODEL = "production"
_BASELINE_HORIZON = "1"
_BASELINE_WINDOW = "four_week"
# Discord の embed の欄の値の長さの上限
_DISCORD_FIELD_VALUE_MAX = DISCORD_EMBED_FIELD_VALUE_LIMIT


def _baseline_window(
    accuracy_reports: Optional[list[dict]],
) -> Optional[tuple[str, dict, Optional[str]]]:
    """最新の採点の JSON の日付と、production・1日先の four_week の節と版の境を返す。

    節が無ければ None。版の境（欄の version_since）が無い・None なら3つ目は None（#3007）。
    """
    if not accuracy_reports:
        return None
    latest = accuracy_reports[-1]
    if not isinstance(latest, dict):
        return None
    models = latest.get("models")
    section = models.get(_BASELINE_MODEL) if isinstance(models, dict) else None
    section = section.get(_BASELINE_HORIZON) if isinstance(section, dict) else None
    window = section.get(_BASELINE_WINDOW) if isinstance(section, dict) else None
    if not isinstance(window, dict) or not isinstance(section, dict):
        return None
    since = section.get("version_since")
    return str(latest.get("date", "")), window, None if since is None else str(since)


def _window_span(window: dict, since: Optional[str]) -> Optional[str]:
    """窓の日数と版の境の文を返す。n_days が無い・数でなければ None（#3007）。"""
    n_days = finite_number(window.get("n_days"))
    if n_days is None:
        return None
    days = f"{int(n_days)}日"
    return days if since is None else f"版の境 {since} から {days}"


def _baseline_text(window: Any) -> Optional[str]:
    """節の多数派の基準・予想の上げ率・基準差の文を返す。鍵が無い・null・数でなければ None。"""
    if not isinstance(window, dict):
        return None
    baseline = finite_number(window.get("majority_baseline_accuracy"))
    up_rate = finite_number(window.get("predicted_up_rate"))
    diff = finite_number(window.get("hit_rate_minus_majority"))
    if baseline is None or up_rate is None or diff is None:
        return None
    return f"多数派の基準={baseline:.1%}, 予想の上げ率={up_rate:.1%}, 基準差={diff:+.1%}"


def _majority_baseline_line(accuracy_reports: Optional[list[dict]]) -> Optional[str]:
    """最新の採点の JSON の production・1日先の four_week から基準の行を作る（#2403）。

    JSON・鍵が無い、値が null・数でないときは None を返す（欠けを0にしない）。
    """
    found = _baseline_window(accuracy_reports)
    if found is None:
        return None
    day, window, since = found
    text = _baseline_text(window)
    if text is None:
        return None
    span = _window_span(window, since)
    span_text = "" if span is None else f"、{span}"
    return (
        f"{text}"
        f" (results/accuracy/{day}.json の"
        f" {_BASELINE_MODEL}・{_BASELINE_HORIZON}日先・{_BASELINE_WINDOW}{span_text})"
    )


def _market_accuracy_lines(accuracy_df) -> list[str]:
    """accuracy_df を market で分けた平均正解率の行を返す（#2436）。

    n_samples があれば件数で重み付けする（#3638）。
    """
    lines = []
    for market, group in accuracy_df.groupby("market", sort=True):
        mean_acc = weighted_accuracy_mean(group)
        lines.append(f"• {market}: 平均正解率 {mean_acc:.1%}（{len(group)} 銘柄）")
    return lines


def _market_baseline_lines(accuracy_reports: Optional[list[dict]]) -> list[str]:
    """four_week の by_market から市場ごとの基準の行を返す（#2436）。

    鍵が無い・null・数でない市場は行を出さない（欠けを0にしない）。
    """
    found = _baseline_window(accuracy_reports)
    if found is None:
        return []
    _, window, since = found
    by_market = window.get("by_market")
    if not isinstance(by_market, dict):
        return []
    span = _window_span(window, since)
    span_text = "" if span is None else f" ({span})"
    lines = []
    for market in sorted(by_market, key=str):
        text = _baseline_text(by_market[market])
        if text is not None:
            lines.append(f"• {market}: {text}{span_text}")
    return lines


def send_weekly_report(
    accuracy_df,
    horizon: int = 1,
    *,
    diff_summary: dict,
    snapshots_df,
    llm_review: Optional[str] = None,
    accuracy_reports: Optional[list[dict]] = None,
    drift_flagged: Optional[set[tuple[str, str]]] = None,
    drift_not_evaluated: Optional[str] = None,
    skewed_weeks: Optional[list[str]] = None,
) -> bool:
    """
    週次パフォーマンスレポートを Discord Webhook に送信する。

    直近の方向正解率・平均誤差を銘柄ごとに集計してレポートする。
    前週スナップショットがあれば先週比変化・改善/悪化上位も表示する。
    全体 Hit Rate が連続 N 週低下していた場合はアラートも送る。

    Args:
        accuracy_df: AnalyticsQuery.drift_summary() の戻り値 DataFrame（空・None なら送信しない）
        horizon: 対象ホライズン
        diff_summary: paper/real 乖離サマリー（入口が AnalyticsQuery から取得して渡す）
        snapshots_df: AnalyticsQuery.weekly_accuracy_snapshots(n_weeks=4) の戻り値。
            前週比較に使うため、入口は今週分のスナップショットを保存した後に取得すること
        llm_review: Claude が生成した講評テキスト（None の場合は講評節を省略）
        accuracy_reports: accuracy_trend.load_accuracy_reports の戻り値（日付の順）。
            最新の JSON の production・1日先の four_week から、多数派の基準・予想の上げ率・
            基準差の行を全体平均正解率の下に足す（#2403）。None・欠け・null なら行を出さない。
            その下に市場ごとの平均正解率と、four_week.by_market の市場ごとの基準の行を足す（#2436）
        drift_flagged: 要注意の印を付ける (market, symbol) の集まり。日次のドリフト検査と同じ
            select_drifted_symbols の判定を入口が渡す（#3373）。None なら正解率 0.45 以下に付ける
        drift_not_evaluated: 判定した銘柄が0の週に、印の代わりに銘柄別の節の下へ出す行（#3404）。
            None なら行を出さない
        skewed_weeks: 予想の向きの片寄りの週の week_start（月報のドリフト検知と同じ判定を入口が
            渡す、#3647）。連続低下の3週のどれかが入れば警告の代わりに判定しない行を出す

    Returns:
        成功時 True、失敗時 False
    """
    import pandas as pd

    if accuracy_df is None or (isinstance(accuracy_df, pd.DataFrame) and accuracy_df.empty):
        logger.info("週次レポート: 精度データなし")
        return False

    now = format_jst(fmt=DISCORD_DATE_FORMAT)
    lines = [f"**[週次パフォーマンスレポート] {now} (horizon={horizon}d)**\n"]

    # 方向正解率でソート（低い順 = 要注意銘柄を先頭に）
    df_sorted = accuracy_df.sort_values("direction_accuracy", ascending=True)
    lines.append("**銘柄別 方向正解率（低い順）**")
    for _, row in df_sorted.head(20).iterrows():
        acc = row.get("direction_accuracy", 0)
        err = row.get("mean_abs_error", 0)
        n = int(row.get("n_samples", 0))
        if drift_flagged is None:
            flagged = acc <= 0.45
        else:
            flagged = (row["market"], row["symbol"]) in drift_flagged
        flag = " ⚠️" if flagged else ""
        lines.append(
            f"• `{row['market']}/{row['symbol']}`"
            f"{symbol_name_suffix(row['market'], row['symbol'])} "
            f"正解率={acc:.1%}, 平均誤差={err:.4f}, N={n}{flag}"
        )
    if drift_not_evaluated:
        lines.append(drift_not_evaluated)

    # 全体サマリー。n_samples があれば件数で重み付けし、下の多数派の基準と物差しをそろえる（#3638）
    mean_acc = weighted_accuracy_mean(accuracy_df)
    lines.append(f"\n**全体平均正解率**: {mean_acc:.1%} ({len(accuracy_df)}銘柄)")
    baseline_line = _majority_baseline_line(accuracy_reports)
    if baseline_line:
        lines.append(baseline_line)
    # 市場ごとの内訳（#2436）。全体の行の文と順は変えず、その下に足す
    lines.extend(_market_accuracy_lines(accuracy_df))
    lines.extend(_market_baseline_lines(accuracy_reports))

    # 前週比較（週次スナップショットが 2 週分以上あれば）。
    # 週の記録どうし（weeks[1] → weeks[0]）を比べ、物差しの違う accuracy_df は使わない（#2871）
    if not snapshots_df.empty:
        weeks = sorted(snapshots_df["week_start"].unique(), reverse=True)
        if len(weeks) >= 2:
            lines.extend(_week_over_week_lines(snapshots_df, weeks[0], weeks[1]))

        # 全体 Hit Rate の週次トレンドで連続低下を検出（N=3 週）。
        # 月報のドリフト検知と同じ線（DRIFT_ALERT_THRESHOLD）で、最も古い週から今の週への
        # 下げの割合が線以上のときだけ出す（#3405）
        _ALERT_CONSECUTIVE_DECLINE_WEEKS = 3
        weekly_mean = _weekly_weighted_mean(snapshots_df).sort_index(ascending=False)
        if len(weekly_mean) >= _ALERT_CONSECUTIVE_DECLINE_WEEKS:
            recent = weekly_mean.iloc[:_ALERT_CONSECUTIVE_DECLINE_WEEKS].tolist()
            is_declining = all(recent[i] < recent[i + 1] for i in range(len(recent) - 1))
            oldest = recent[-1]
            drop_ratio = (oldest - recent[0]) / oldest if oldest > 0 else 0.0
            alert_weeks = [str(w) for w in weekly_mean.index[:_ALERT_CONSECUTIVE_DECLINE_WEEKS]]
            # 月報と同じく、予想の向きの片寄りの週を含むときは判定しない（#3647）
            skewed = [w for w in alert_weeks if w in set(map(str, skewed_weeks or []))]
            if is_declining and drop_ratio >= DRIFT_ALERT_THRESHOLD and skewed:
                lines.append(f"\n判定しない（予想の向きの片寄り: {', '.join(skewed)}）")
            elif is_declining and drop_ratio >= DRIFT_ALERT_THRESHOLD:
                weeks_str = ", ".join(weekly_mean.index[:_ALERT_CONSECUTIVE_DECLINE_WEEKS].tolist())
                values_str = " → ".join(f"{v:.1%}" for v in reversed(recent))
                lines.append(
                    f"\n⚠️ **アラート: 全体 Hit Rate が {_ALERT_CONSECUTIVE_DECLINE_WEEKS} 週連続で低下しています**"
                    f" ({weeks_str}) {values_str}"
                    f"（下げの割合 {drop_ratio:.1%}、線 {DRIFT_ALERT_THRESHOLD:.1%}）"
                )

    tracked = diff_summary.get("tracked_count", 0)
    if tracked > 0:
        # 件数が0のときの平均はアダプタが 0.0 で補った値なので、計測値として出さない（#2798）
        has_paper_fills = diff_summary.get("paper_filled_count", tracked) > 0
        has_comparable = diff_summary["comparable_count"] > 0
        na = "N/A"
        paper_slip = f"{diff_summary['avg_paper_slippage']:.3%}" if has_paper_fills else na
        real_slip = f"{diff_summary['avg_real_slippage']:.3%}" if has_comparable else na
        price_diff = f"{diff_summary['avg_abs_price_diff']:.3f}" if has_comparable else na
        diff_ratio = f"{diff_summary['avg_abs_diff_ratio']:.3%}" if has_comparable else na
        max_diff = f"{diff_summary['max_abs_price_diff']:.3f}" if has_comparable else na
        lines.append("\n**paper/real 乖離サマリー（直近7日）**")
        lines.append(
            "• " f"tracked={tracked}件, " f"comparable={diff_summary['comparable_count']}件"
        )
        lines.append("• " f"平均paper slippage={paper_slip}, " f"平均real slippage={real_slip}")
        lines.append(
            "• " f"平均価格差={price_diff}, " f"平均乖離率={diff_ratio}, " f"最大価格差={max_diff}"
        )

    if llm_review:
        lines.append("\n**🧠 Claude 講評**")
        lines.append(llm_review)

    return send_webhook_text_chunked("\n".join(lines))


def _weekly_weighted_mean(snapshots_df: Any) -> Any:
    """週ごとの direction_accuracy を n_samples で重み付けした平均（#3623）。

    月報のドリフト判定と同じ物差しにする。n_samples の列が無いか、週の n_samples が
    全部欠け（または合計0）のときは銘柄ごとの単純平均に倒す。
    """
    import pandas as pd

    simple = snapshots_df.groupby("week_start")["direction_accuracy"].mean()
    if "n_samples" not in snapshots_df.columns:
        return simple
    acc = pd.to_numeric(snapshots_df["direction_accuracy"], errors="coerce")
    n = pd.to_numeric(snapshots_df["n_samples"], errors="coerce")
    valid = acc.notna() & n.notna() & (n > 0)
    grouped = snapshots_df.assign(_w=n.where(valid), _wa=(acc * n).where(valid)).groupby(
        "week_start"
    )
    total = grouped["_w"].sum(min_count=1)
    return (grouped["_wa"].sum(min_count=1) / total).where(total > 0, simple)


def _week_over_week_lines(snapshots_df: Any, latest_week: Any, prev_week: Any) -> list[str]:
    """前週比の改善・悪化の上位5銘柄の行。両週とも件数が下限に届く銘柄だけを並べる（#3607）。

    下限は WEEKLY_DELTA_MIN_SAMPLES。行に両週の N を書き、届かず外した銘柄の数を1行で書く。
    n_samples の列が無い記録は件数0とみなす。
    """
    import pandas as pd

    cols = ["market", "symbol", "direction_accuracy", "n_samples"]
    snaps = snapshots_df
    if "n_samples" not in snaps.columns:
        snaps = snaps.assign(n_samples=0)
    latest_df = snaps[snaps["week_start"] == latest_week][cols]
    prev_df = snaps[snaps["week_start"] == prev_week][cols].rename(
        columns={"direction_accuracy": "prev_accuracy", "n_samples": "prev_n"}
    )
    merged = latest_df.merge(prev_df, on=["market", "symbol"], how="inner")
    if merged.empty:
        return []

    lines = [f"\n**前週比 Hit Rate 変化（比較週: {prev_week}）**"]
    min_n = WEEKLY_DELTA_MIN_SAMPLES
    n_now = pd.to_numeric(merged["n_samples"], errors="coerce").fillna(0)
    n_prev = pd.to_numeric(merged["prev_n"], errors="coerce").fillna(0)
    enough = (n_now >= min_n) & (n_prev >= min_n)
    eligible = merged[enough].copy()
    n_excluded = int((~enough).sum())
    if eligible.empty:
        lines.append(
            f"両週とも件数が下限 {min_n} 件に届く銘柄が無く、上位を並べない（{len(merged)}銘柄）"
        )
        return lines

    eligible["delta"] = eligible["direction_accuracy"] - eligible["prev_accuracy"]
    for title, top in (
        ("改善上位 5 銘柄:", eligible.nlargest(5, "delta")),
        ("悪化上位 5 銘柄:", eligible.nsmallest(5, "delta")),
    ):
        lines.append(title)
        for _, r in top.iterrows():
            sign = "+" if r["delta"] >= 0 else ""
            lines.append(
                f"• `{r['market']}/{r['symbol']}`"
                f"{symbol_name_suffix(r['market'], r['symbol'])} "
                f"{r['prev_accuracy']:.1%} → {r['direction_accuracy']:.1%} "
                f"({sign}{r['delta']:.1%}) N={int(r['prev_n'])}→{int(r['n_samples'])}"
            )
    if n_excluded:
        lines.append(f"下限 {min_n} 件に届かず外した銘柄: {n_excluded}")
    return lines


def _record_value(value: Any) -> str:
    """学習の記録の値を、JSON の数のまま読める文字にする（欠け・NaN は null）。"""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        number = float(value)
        if math.isnan(number):
            return "null"
        return str(value) if isinstance(value, int) else f"{number:.4g}"
    return str(value)


def _training_row_line(row: dict) -> str:
    """results/unified_training の1行を、知らせの1行にする（#2435）。"""
    gap = finite_number(row.get("up_rate_gap"))
    gap_str = "null" if gap is None else f"{gap:+.4g}"
    return (
        f"• {row.get('model_name')} {row.get('date')}:"
        f" val_pred_std={_record_value(row.get('val_pred_std'))},"
        f" is_constant={_record_value(row.get('is_constant'))},"
        f" 上げ率 予想={_record_value(row.get('val_predicted_up_rate'))}"
        f"/実際={_record_value(row.get('val_actual_up_rate'))} (ずれ={gap_str}),"
        f" best_iteration={_record_value(row.get('best_iteration'))}"
        f"/trees={_record_value(row.get('trees'))}"
    )


def send_weekly_training_completion(
    models: list,
    training_rows: Optional[list[dict]] = None,
    retrain_skipped: bool = False,
) -> bool:
    """
    週次モデル学習完了通知を Discord Webhook に送信する。

    Args:
        models: 学習したモデル名のリスト
        training_rows: results/unified_training の各モデルの最後の行（#2435）。
            渡されたときはモデルごとに1行、学習の確かめの数の欄を足す。
            None・空なら欄は足さない
        retrain_skipped: challenger の学び直しを飛ばした週なら True（#2477）。
            飛ばしたことが分かる欄を足す

    Returns:
        成功時 True、失敗時 False
    """
    models_str = "\n".join(f"• {m}" for m in models) or "なし"
    fields: list[dict] = [
        jst_time_field(),
        {"name": "📦 学習モデル数", "value": f"{len(models):,} 件", "inline": True},
        {"name": "🏷 学習済みモデル", "value": models_str, "inline": False},
    ]
    if retrain_skipped:
        fields.append(
            {
                "name": "⏭ 学び直し",
                "value": "challenger の学び直しを飛ばした（入れ替えで窓が空。続けて1週まで）",
                "inline": False,
            }
        )
    if training_rows:
        fields.append(
            {
                "name": "📐 学習の確かめ",
                "value": "\n".join(_training_row_line(row) for row in training_rows),
                "inline": False,
            }
        )
    return send_status_fields(WEEKLY_TRAINING_COMPLETION, fields)


def send_walk_forward_report_completion(result: dict) -> bool:
    """
    Walk-Forward 比較レポート完了通知を Discord Webhook に送信する。

    サマリー（成功/失敗件数）を embed で送信した後、
    Markdown 比較レポートの内容をテキストで分割送信する。

    Args:
        result: run_walk_forward_comparison_report() の戻り値辞書

    Returns:
        成功時 True、失敗時 False
    """
    success_count = result.get("success", 0)
    failed_count = result.get("failed", 0)
    total_count = result.get("total", 0)
    markdown_path = result.get("markdown_path")
    previous_path = result.get("previous_path")

    spec = get_walk_forward_report_spec(failed_count=failed_count, total_count=total_count)
    fields: list[dict] = [
        jst_time_field(),
        {"name": "✅ 成功", "value": f"{success_count:,} 銘柄", "inline": True},
        {"name": "❌ 失敗", "value": f"{failed_count:,} 銘柄", "inline": True},
        {"name": "📊 合計", "value": f"{total_count:,} 銘柄", "inline": True},
        {
            "name": "📄 前回比較",
            "value": previous_path if previous_path else "なし（初回実行）",
            "inline": False,
        },
    ]
    # 引き継いだ数と失敗した銘柄は、あるときだけ足す。キーの無い古い辞書は今の欄のまま（#2495）
    resumed = result.get("resumed") or 0
    if resumed > 0:
        fields.append(
            {"name": "♻️ 前の回から引き継いだ", "value": f"{resumed:,} 銘柄", "inline": True}
        )
    failed_symbols = result.get("failed_symbols") or []
    if failed_symbols:
        fields.append(
            {
                "name": "❌ 失敗した銘柄",
                "value": "\n".join(failed_symbols)[:_DISCORD_FIELD_VALUE_MAX],
                "inline": False,
            }
        )
    ok = send_status_fields(spec, fields)

    if markdown_path:
        try:
            if not send_text_file_chunked(markdown_path, preserve_lines=False):
                ok = False
        except Exception as e:
            logger.error("Walk-Forwardレポートテキスト送信失敗: %s", e)
            ok = False

    return ok


def send_walk_forward_report_failure(error: str) -> bool:
    """
    Walk-Forward 比較レポートが全体で失敗したことを Discord Webhook に送信する（#986）。

    今週の比較 CSV は書かれていないため、月次の KPI は前回の CSV のままになることを添える。

    Args:
        error: 失敗の内容

    Returns:
        成功時 True、失敗時 False
    """
    fields: list[dict] = [
        jst_time_field(),
        {"name": "❌ エラー", "value": error[:1000] or "不明", "inline": False},
        {
            "name": "📄 比較レポート",
            "value": "今週分は作られていません（月次の KPI は前回の CSV のまま）",
            "inline": False,
        },
    ]
    return send_status_fields(WALK_FORWARD_REPORT_ERROR, fields)


def send_monthly_report_notification(
    target_month: str,
    net_return: Optional[float],
    max_drawdown: Optional[float],
    sharpe_ratio: Optional[float],
    hit_rate: Optional[float],
    avg_slippage: Optional[float],
    symbol_count: Optional[int],
    report_path: Optional[str] = None,
) -> bool:
    """
    月次レポート生成完了通知を Discord に送信する（R-203）。

    Args:
        target_month: 対象年月 "YYYY-MM"
        net_return:   Net Return（WF fold 平均）
        max_drawdown: Max Drawdown（WF fold 平均）
        sharpe_ratio: Sharpe Ratio（WF fold 平均）
        hit_rate:     方向一致率（直近30日）
        avg_slippage: 平均スリッページ
        symbol_count: 集計銘柄数
        report_path:  保存先 Markdown ファイルパス（任意）

    Returns:
        送信成功時 True、失敗時 False
    """

    def _fmt(val: Optional[float], pct: bool = False, decimals: int = 2) -> str:
        if val is None:
            return "N/A"
        if pct:
            return f"{val * 100:.{decimals}f}%"
        return f"{val:.{decimals}f}"

    fields: list[dict] = [
        {"name": "📅 対象月", "value": target_month, "inline": True},
        jst_time_field(),
        {"name": "💹 Net Return", "value": _fmt(net_return, pct=True), "inline": True},
        {"name": "📉 Max Drawdown", "value": _fmt(max_drawdown, pct=True), "inline": True},
        {"name": "📈 Sharpe Ratio", "value": _fmt(sharpe_ratio), "inline": True},
        {"name": "🎯 Hit Rate", "value": _fmt(hit_rate, pct=True), "inline": True},
        {"name": "💧 Avg Slippage", "value": _fmt(avg_slippage, pct=True), "inline": True},
        {
            "name": "🏷 集計銘柄数",
            "value": f"{symbol_count:,}" if symbol_count is not None else "N/A",
            "inline": True,
        },
    ]
    if report_path:
        fields.append({"name": "📁 保存先", "value": report_path, "inline": False})
    return send_status_fields(MONTHLY_REPORT_COMPLETION, fields)
