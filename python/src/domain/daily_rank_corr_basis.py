"""daily_rank_corr と prediction_std の束ね方の印（#2247）。

採点の JSON（prediction/accuracy_report.py、#2219）と昇格ゲートの結果の JSON
（prediction/promotion_gate.py、#2235）が頭に書き、reporting の流れの表が読む。
書く側の prediction と読む側の reporting は BC の独立の契約で互いを import できないため、
両方が参照できる共有カーネルに1か所で置く。

- DAILY_RANK_CORR_BASIS: 今の束ね方（市場と取引日ごと）
- LEGACY_DAILY_RANK_CORR_BASIS: 印の無い古い JSON の束ね方（predicted_at ごと）
"""

DAILY_RANK_CORR_BASIS = "market_day"
LEGACY_DAILY_RANK_CORR_BASIS = "predicted_at"
