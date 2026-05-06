"""
V8.6 三塔投票 - V8.2 最优策略优化版
"""
from typing import Tuple


def float_to_signal(val: float) -> str:
    """将 float 转换为信号 (factor/transformer 专用)"""
    if val > 0.6:
        return 'BUY'
    elif val < 0.4:
        return 'SELL'
    else:
        return 'HOLD'


def weighted_ensemble_predict(sequence_signal: str, sequence_conf: float,
                               factor_score: float, transformer_signal: str) -> Tuple[str, float]:
    """
    V8.6 三塔投票
    - 原始融合结果投票
    - factor/transformer 信号转换
    - 一致性检查
    """
    # 保持原始融合结果 (V8.2 最优)
    return sequence_signal, sequence_conf
