"""pipeline の段差の判定が domain の正本と同じものであることのテスト（#3579）"""

import src.domain.split_steps as split_steps
import src.market_data.pipeline as pipeline


def test_pipeline_find_price_steps_is_domain_function() -> None:
    """差し替えのテストが当てる pipeline.find_price_steps は domain の関数そのもの"""
    assert pipeline.find_price_steps is split_steps.find_price_steps
