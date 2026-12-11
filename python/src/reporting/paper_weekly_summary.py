"""紙の売買の週の成績を Discord の1通の文に組む（#3011）。

results/paper/YYYY-Www.json の中身（dict）を受けて、市場ごとに週の騰落率・
ベンチマークの騰落率・超過の騰落率・投資比率・約定の数などを並べた文を返す。
null の値は「-」と書き、0 と分ける。週のファイルの中身と書き方は変えない（見える化だけ）。
"""

from typing import Any, Mapping

_MISSING = "-"


def _pct(value: Any, signed: bool = True) -> str:
    """比率を百分率の文にする。None は「-」"""
    if value is None:
        return _MISSING
    return f"{float(value) * 100:+.2f}%" if signed else f"{float(value) * 100:.2f}%"


def _count(value: Any) -> str:
    """銘柄の一覧の数。None は「-」"""
    return _MISSING if value is None else str(len(value))


def _fills(value: Any) -> str:
    """約定の数。None は「-」"""
    return _MISSING if value is None else f"{int(value)}件"


def _flag(value: Any) -> str:
    """真偽の値。None は「-」"""
    if value is None:
        return _MISSING
    return "はい" if value else "いいえ"


def _market_lines(market: str, row: Mapping[str, Any]) -> list[str]:
    """1市場の2行を返す"""
    ticker = row.get("benchmark_ticker") or _MISSING
    return [
        f"【{market}】週 {_pct(row.get('weekly_return'))}"
        f"｜ベンチマーク {ticker} {_pct(row.get('benchmark_return'))}"
        f"｜超過 {_pct(row.get('excess_return'))}"
        f"｜投資比率 {_pct(row.get('exposure'), signed=False)}"
        f"｜約定 {_fills(row.get('fills'))}",
        f"　部分の週 {_flag(row.get('partial_week'))}"
        f"｜分割の取れない銘柄 {_count(row.get('split_fetch_failed'))}"
        f"｜週末の終値の無い銘柄 {_count(row.get('missing_week_end_close'))}",
    ]


def format_paper_weekly_summary(data: Mapping[str, Any]) -> str:
    """週のファイルの dict から、Discord へ送る1通の文を返す。

    Args:
        data: results/paper/YYYY-Www.json を読んだ dict

    Returns:
        市場ごとの週の成績を並べた文
    """
    week = data.get("week") or _MISSING
    start = data.get("start") or _MISSING
    end = data.get("end") or _MISSING
    lines = [f"📊 紙の売買の週の成績 {week}（{start}〜{end}）"]
    markets = data.get("markets") or {}
    if not markets:
        lines.append("市場の行なし")
    for market in sorted(markets):
        lines.extend(_market_lines(market, markets[market] or {}))
    return "\n".join(lines)
