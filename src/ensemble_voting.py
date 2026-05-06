"""
V8.5 加权投票 - 以 sequence 为主，factor/transformer 辅助
"""
import numpy as np
from typing import List, Tuple

def float_to_signal(val: float) -> str:
    """将 float 转换为信号"""
    if val > 0.3:
        return 'BUY'
    elif val < -0.3:
        return 'SELL'
    else:
        return 'HOLD'


def weighted_ensemble_predict(sequence_signal: str, sequence_conf: float,
                               factor_score: float, transformer_signal: str) -> Tuple[str, float]:
    """
    加权集成预测 - Sequence 主导 (60%), Factor/Transformer 辅助 (各 20%)
    
    V8.5 策略:
    - Sequence 权重 60% (最可靠的 LSTM 模型)
    - Factor 权重 20% (辅助判断)
    - Transformer 权重 20% (辅助判断)
    """
    factor_signal = float_to_signal(factor_score)
    
    # 如果所有塔都 BUY
    if sequence_signal == 'BUY' and factor_signal == 'BUY' and transformer_signal == 'BUY':
        return 'BUY', min(sequence_conf + 0.2, 0.95)
    
    # 如果所有塔都 SELL
    if sequence_signal == 'SELL' and factor_signal == 'SELL' and transformer_signal == 'SELL':
        return 'SELL', min(sequence_conf + 0.2, 0.95)
    
    # Sequence 主导 + 至少 1 个辅助一致
    if sequence_signal == 'BUY' and (factor_signal == 'BUY' or transformer_signal == 'BUY'):
        return 'BUY', sequence_conf * 0.8 + 0.1
    
    if sequence_signal == 'SELL' and (factor_signal == 'SELL' or transformer_signal == 'SELL'):
        return 'SELL', sequence_conf * 0.8 + 0.1
    
    # 仅 Sequence 信号，信心减半
    if sequence_signal != 'HOLD':
        return sequence_signal, sequence_conf * 0.5
    
    # 全部 HOLD
    return 'HOLD', 0.5
