"""
V8.8 修正版 - 矫正 factor/transformer 信号映射
"""
from typing import Tuple


def weighted_ensemble_predict(sequence_signal: str, sequence_conf: float,
                               factor_score: float, transformer_signal: str) -> Tuple[str, float]:
    """
    V8.8 修正版
    factor_score 是 -1~1 的信号，>0=BUY, <0=SELL
    transformer 可能是 'neutral' 字符串
    """
    # Factor 信号矫正: 原 float_to_signal(0.16~0.32) 被错误转为 SELL
    factor_is_buy = float(factor_score) > 0
    factor_is_sell = float(factor_score) < 0
    
    # Transformer 转义
    tf_str = str(transformer_signal)
    tf_is_buy = tf_str == 'BUY'
    tf_is_sell = tf_str == 'SELL'
    
    # 多数投票
    buy_votes = (1 if sequence_signal == 'BUY' else 0) + (1 if factor_is_buy else 0) + (1 if tf_is_buy else 0)
    sell_votes = (1 if sequence_signal == 'SELL' else 0) + (1 if factor_is_sell else 0) + (1 if tf_is_sell else 0)
    
    if buy_votes >= sell_votes and buy_votes >= 2:
        return 'BUY', min(sequence_conf + 0.1, 0.85)
    elif sell_votes > buy_votes and sell_votes >= 2:
        return 'SELL', min(sequence_conf + 0.1, 0.85)
    
    return sequence_signal, sequence_conf
