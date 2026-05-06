"""
V8.0 集成投票模型 - 3 模型简化版
目标：胜率 60%+
"""
import numpy as np
from typing import List, Tuple

class EnsembleVoting:
    """3 模型投票集成"""
    
    def __init__(self):
        self.min_agreement = 1  # 至少 1 个模型支持 (V8.1 放宽)
    
    def predict(self, signals: List[str], confidences: List[float]) -> Tuple[str, float]:
        """
        集成预测
        
        Args:
            signals: [模型 1 信号，模型 2 信号，模型 3 信号]
            confidences: [模型 1 置信度，模型 2 置信度，模型 3 置信度]
        
        Returns:
            (最终信号，最终置信度)
        """
        if len(signals) != len(confidences):
            return 'HOLD', 0.5
        
        # 统计各信号票数
        votes = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
        vote_conf = {'BUY': [], 'SELL': [], 'HOLD': []}
        
        for signal, conf in zip(signals, confidences):
            votes[signal] += 1
            vote_conf[signal].append(conf)
        
        # 找出得票最多的信号
        max_signal = max(votes, key=votes.get)
        max_votes = votes[max_signal]
        
        # 检查是否达到最低一致性要求
        if max_votes >= self.min_agreement:
            # 计算平均置信度
            avg_conf = np.mean(vote_conf[max_signal])
            return max_signal, min(avg_conf + 0.1, 0.95)  # 集成提升置信度
        else:
            # 分歧太大，返回 HOLD
            return 'HOLD', 0.5


def float_to_signal(val: float) -> str:
    """将 float 转换为信号 - V8.3 平衡版"""
    if val > 0.5:
        return 'BUY'
    elif val < -0.5:
        return 'SELL'
    else:
        return 'HOLD'

def ensemble_predict(sequence_result, factor_result, transformer_result) -> Tuple[str, float]:
    """
    便捷函数：3 塔集成预测
    
    Args:
        sequence_result: (signal, confidence)
        factor_result: (factor_score: float, confidence) 或 (signal, confidence)
        transformer_result: (transformer_score: float, confidence) 或 (signal, confidence)
    
    Returns:
        (final_signal, final_confidence)
    """
    ensemble = EnsembleVoting()
    
    # 转换 factor 和 transformer 的 float 为信号
    factor_sig = factor_result[0] if isinstance(factor_result[0], str) else float_to_signal(factor_result[0])
    transformer_sig = transformer_result[0] if isinstance(transformer_result[0], str) else float_to_signal(transformer_result[0])
    
    signals = [sequence_result[0], factor_sig, transformer_sig]
    confidences = [sequence_result[1], factor_result[1], transformer_result[1]]
    
    return ensemble.predict(signals, confidences)
