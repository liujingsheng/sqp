"""
V8.7 简化版 - 直接返回融合结果
"""
from typing import Tuple


def weighted_ensemble_predict(sequence_signal: str, sequence_conf: float,
                               factor_score: float, transformer_signal: str) -> Tuple[str, float]:
    """直接返回原始融合结果"""
    return sequence_signal, sequence_conf
