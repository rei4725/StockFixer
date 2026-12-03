-- 0013_rule_outcomes_excess_return_postgres: rule_signal_outcomes に超過の騰落の列を足す (#2520)。
-- signed_excess_return は、同じ日・同じ市場・同じ horizon の全銘柄の平均の騰落を引いた騰落に
-- シグナルの向きを掛けたもの。今の hit・baseline・signed_return と edge は変えない。
-- 表は scoring の ensure_scoring_tables が作るので、まだ無ければ何もしない。
-- 今ある行は NULL のまま残し、日次の採点し直し（全期間の上書き）が埋める。2回流しても壊れない。
ALTER TABLE IF EXISTS rule_signal_outcomes ADD COLUMN IF NOT EXISTS signed_excess_return DOUBLE PRECISION;
