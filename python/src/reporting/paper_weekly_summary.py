"""紙の売買の週の成績を Discord の1通の文に組む（#3011）。

results/paper/YYYY-Www.json の中身（dict）を受けて、市場ごとに週の騰落率・
ベンチマークの騰落率・超過の騰落率・投資比率・約定の数などを並べた文を返す。
null の値は「-」と書き、0 と分ける。週のファイルの中身と書き方は変えない（見える化だけ）。
市場の2行の後の3行目に、始まりからの最大の落ち込み・年率・Calmar と、ベンチマークの
同じ3つを書く（#3239）。落ち込みと年率は百分率、Calmar は小数2桁。
2行目の末に、記録待ちの分割の段差で欠けにした銘柄（pending_split_step）の数を書く。
欄の無い古い週は「-」と書く（#3317）。
週のファイルに cores.allocation の鍵があるときだけ、市場の行の後ろに核の allocation の
2行（週の騰落・投資比率・約定の数と、落ち込み・年率・Calmar）を足す。鍵が null の週は
記録の前と分かる1行にする。cores の無い週の文は変えない（#3680）。
市場の行の core_source が regime_leverage_log の週だけ、1行目の末に核 regime の評価額と
分かる印を足す（書く側は us にだけ書く）。鍵の無い週と null の週の文は変えない（#3694）。
その核の印の後ろに、benchmark_currency が JPY なら円で、USD ならドルのまま指数と比べたと
分かる印を足す。核の印の無い週・鍵の無い週・null の週の文は変えない（#3749）。
"""

from typing import Any, Mapping, Optional

_MISSING = "-"
# 週のファイルの markets と並ぶ核の戦略の置き場と、その中の allocation の鍵（#3660）
_CORES_KEY = "cores"
_ALLOCATION_KEY = "allocation"
# 市場の行を核 regime の評価額で書いたかの印の鍵と値（書く側の paper_weekly_backfill と同じ。#3694）
_CORE_SOURCE_KEY = "core_source"
_CORE_SOURCE = "regime_leverage_log"
_CORE_SOURCE_MARK = "｜核 regime の評価額"
# 核の週の比べる指数の通貨の鍵と印（書く側の paper_weekly_regime と同じ鍵。#3710・#3749）
_BENCHMARK_CURRENCY_KEY = "benchmark_currency"
_BENCHMARK_CURRENCY_MARKS = {"JPY": "｜指数は円で比べた", "USD": "｜指数はドルのまま比べた"}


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


def _ratio(value: Any) -> str:
    """Calmar を小数2桁の文にする。None は「-」"""
    return _MISSING if value is None else f"{float(value):.2f}"


def _drawdown_part(row: Mapping[str, Any], prefix: str) -> str:
    """最大の落ち込み・年率・Calmar の3つを1つの文にする（#3239）"""
    return (
        f"最大の落ち込み {_pct(row.get(prefix + 'max_drawdown'), signed=False)}"
        f"｜年率 {_pct(row.get(prefix + 'annualized_return'))}"
        f"｜Calmar {_ratio(row.get(prefix + 'calmar'))}"
    )


def _market_lines(market: str, row: Mapping[str, Any]) -> list[str]:
    """1市場の3行を返す（3行目は始まりからの落ち込み・年率・Calmar。#3239）"""
    ticker = row.get("benchmark_ticker") or _MISSING
    mark = ""
    if row.get(_CORE_SOURCE_KEY) == _CORE_SOURCE:
        currency = row.get(_BENCHMARK_CURRENCY_KEY)
        mark = _CORE_SOURCE_MARK + _BENCHMARK_CURRENCY_MARKS.get(str(currency), "")
    return [
        f"【{market}】週 {_pct(row.get('weekly_return'))}"
        f"｜ベンチマーク {ticker} {_pct(row.get('benchmark_return'))}"
        f"｜超過 {_pct(row.get('excess_return'))}"
        f"｜投資比率 {_pct(row.get('exposure'), signed=False)}"
        f"｜約定 {_fills(row.get('fills'))}{mark}",
        f"　部分の週 {_flag(row.get('partial_week'))}"
        f"｜分割の取れない銘柄 {_count(row.get('split_fetch_failed'))}"
        f"｜週末の終値の無い銘柄 {_count(row.get('missing_week_end_close'))}"
        f"｜記録待ちの分割の銘柄 {_count(row.get('pending_split_step'))}",
        f"　{_drawdown_part(row, '')}｜ベンチマーク {_drawdown_part(row, 'benchmark_')}",
    ]


def _allocation_lines(row: Optional[Mapping[str, Any]]) -> list[str]:
    """核の allocation の行（#3680）。記録の前の週（null）は1行で返す"""
    if row is None:
        return [f"【{_ALLOCATION_KEY}】記録の前の週（行なし）"]
    ticker = row.get("benchmark_ticker") or _MISSING
    return [
        f"【{_ALLOCATION_KEY}】週 {_pct(row.get('weekly_return'))}"
        f"｜投資比率 {_pct(row.get('exposure'), signed=False)}"
        f"｜最大の投資比率 {_pct(row.get('max_exposure'), signed=False)}"
        f"｜約定 {_fills(row.get('fills'))}",
        f"　{_drawdown_part(row, '')}｜ベンチマーク {ticker} {_drawdown_part(row, 'benchmark_')}",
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
    cores = data.get(_CORES_KEY)
    if isinstance(cores, Mapping) and _ALLOCATION_KEY in cores:
        lines.extend(_allocation_lines(cores[_ALLOCATION_KEY]))
    return "\n".join(lines)
