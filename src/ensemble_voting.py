"""
V8.2 集成投票模型 - 回退 V8.0 + 精准 BUY 保护
目标：胜率 60%+
"""
import numpy as np
from typing import List, Tuple

class EnsembleVoting:
    """3 模型投票集成"""
    
    def __init__(self, market_state: str = 'sideways'):
        self.market_state = market_state
    
    def predict(self, signals: List[str], confidences: List[float]) -> Tuple[str, float]:
        if len(signals) != len(confidences):
            return 'HOLD', 0.5
        
        votes = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
        vote_conf = {'BUY': [], 'SELL': [], 'HOLD': []}
        
        for signal, conf in zip(signals, confidences):
            votes[signal] += 1
            vote_conf[signal].append(conf)
        
        max_signal = max(votes, key=votes.get)
        max_votes = votes[max_signal]
        
        # V8.3: 宏观市场择时
        seq_signal, seq_conf = signals[0], confidences[0]
        
        # 牛市：完全信任投票结果，不强制转换
        if self.market_state == 'bull':
            if max_votes >= 1:
                avg_conf = np.mean(vote_conf[max_signal])
                return max_signal, min(avg_conf + 0.08, 0.90)
        
        # 熊市/震荡：V8.2 逻辑 - LSTM BUY 保护
        if (seq_signal == 'BUY' and seq_conf > 0.72 
            and self.market_state != 'bear'):
            if max_signal != 'BUY' and votes['BUY'] >= 1:
                avg_conf = np.mean(vote_conf['BUY'])
                return 'BUY', min(avg_conf + 0.05, 0.72)
        
        # 标准投票 (V8.0 逻辑)
        if max_votes >= 1:
            avg_conf = np.mean(vote_conf[max_signal])
            return max_signal, min(avg_conf + 0.10, 0.95)
        
        return 'HOLD', 0.5


def float_to_signal(val: float) -> str:
    """将 float 转换为信号"""
    if val > 0.6:
        return 'BUY'
    elif val < 0.4:
        return 'SELL'
    else:
        return 'HOLD'

def ensemble_predict(sequence_result, factor_result, transformer_result,
                     market_state: str = 'sideways') -> Tuple[str, float]:
    ensemble = EnsembleVoting(market_state=market_state)
    
    factor_sig = factor_result[0] if isinstance(factor_result[0], str) else float_to_signal(factor_result[0])
    transformer_sig = transformer_result[0] if isinstance(transformer_result[0], str) else float_to_signal(transformer_result[0])
    
    signals = [sequence_result[0], factor_sig, transformer_sig]
    confidences = [sequence_result[1], factor_result[1], transformer_result[1]]
    
    return ensemble.predict(signals, confidences)
