-- 0014_paper_orders_settled_at_postgres: paper_orders に約定を書いた時刻の列を足す (#3123)。
-- 前の日の足で約定させた据え置きの指値は filled_at を足の日の引けで書く (#2999) ため、
-- 日次損失と連続損失の窓は、書いた時刻 settled_at で見る。filled_at と評価額の数えは変えない。
-- 今ある行は NULL のまま残し、窓は COALESCE(settled_at, filled_at) で見る。2回流しても壊れない。
ALTER TABLE paper_orders ADD COLUMN IF NOT EXISTS settled_at TIMESTAMP;
