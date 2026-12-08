"""紙の約定の回の、注文ごとの行き先（#2876）。

settle_pending_orders が1件ごとに、約定・据え置き・失効・断り・例外のどれになったかを理由とともに
残す。約定の値段・DB の行・ログの文には効かない。results/settle への書き出しは
orchestration/jobs/settle_record.py が行う。
"""

from dataclasses import dataclass

FILLED = "filled"
# 足の日がシグナル日以前、または今日（JST）の行がまだ無い（pending 据え置き）
HELD_NO_BAR = "held_no_bar"
HELD_AFTER_CLOSE = "held_after_close"  # 注文が足の日の引けの後（翌営業日の足で約定）
HELD_NAN = "held_nan"  # OHLC が NaN
HELD_SPLIT = "held_split"  # 分割の比の食い違いで直せない
HELD_LIMIT = "held_limit"  # 場中の足で指値未達、引けた足を待つ
EXPIRED = "expired"  # 指値未達で失効
REJECTED_CASH = "rejected_cash"  # 現金不足の買い
REJECTED_NO_POSITION = "rejected_no_position"  # 保有の無い決済
PRICE_UNAVAILABLE = "price_unavailable"  # 株価が取れない
CLAIMED_ELSEWHERE = "claimed_elsewhere"  # 読んだ後に別の約定の回が取った
ERROR = "error"  # 例外で pending に据え置いた


@dataclass(frozen=True)
class SettleOutcome:
    """1件の注文の行き先と理由"""

    order_id: str
    symbol: str
    side: int
    outcome: str
    reason: str
