"""
週次パフォーマンスレポートの本文の行を組む純な部品（#3685）。

notifications_report.send_weekly_report から呼ぶ。多数派の基準の行と、週の比べの行を返す。
送信はしない。notifications_report.py が行数の上限に近づいたため移した。
"""

from typing import Any, Optional

from src.reporting.accuracy_mean import weighted_accuracy_mean
from src.reporting.drift_thresholds import WEEKLY_DELTA_MIN_SAMPLES
from src.reporting.json_reports import finite_number
from src.utils.db.symbol_master import symbol_name_suffix

_BASELINE_MODEL = "production"
_BASELINE_HORIZON = "1"
_BASELINE_WINDOW = "four_week"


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
