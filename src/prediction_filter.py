"""
预测过滤层 V6.0
核心原则：宁可错过，不可做错
只有高置信度 + 多塔一致的预测才输出
"""

import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class TowerVote:
    """塔的投票"""
    tower_name: str
    signal: str  # BUY/SELL/HOLD
    confidence: float
    weight: float


class PredictionFilter:
    """预测过滤器 V6.0"""
    
    def __init__(self):
        # V6.1: 更严格过滤
        self.min_confidence = 0.80  # 最低置信度
        self.agreement_threshold = 0.70  # 一致性阈值 (提高)
        
    def filter(self, tower_votes: list, base_signal: str, base_confidence: float) -> Tuple[str, float]:
        """
        过滤预测结果
        
        Args:
            tower_votes: 各塔的投票 [(TowerVote), ...]
            base_signal: 基础预测信号
            base_confidence: 基础置信度
            
        Returns:
            (filtered_signal, filtered_confidence)
        """
        # 1. 置信度过滤 - 低于阈值直接 HOLD
        if base_confidence < self.min_confidence:
            print(f"[V6.0 过滤] 置信度过低：{base_confidence:.2f} < {self.min_confidence} → HOLD")
            return 'HOLD', max(base_confidence, 0.5)
        
        # 2. 投票一致性检查
        vote_result = self._check_agreement(tower_votes)
        
        if not vote_result['agreed']:
            print(f"[V6.0 过滤] 塔之间分歧大 → HOLD (一致性={vote_result['score']:.2f})")
            return 'HOLD', 0.5
        
        # 3. 加权置信度
        weighted_conf = self._calc_weighted_confidence(tower_votes)
        
        # 4. 最终决策
        final_signal = vote_result['signal']
        final_confidence = min(weighted_conf, 0.95)
        
        print(f"[V6.0 过滤] {base_signal}→{final_signal} 置信度：{base_confidence:.2f}→{final_confidence:.2f}")
        
        return final_signal, final_confidence
    
    def _check_agreement(self, tower_votes: list) -> Dict:
        """
        检查塔之间的一致性
        
        规则：
        - 至少 2 个塔同意 (且权重和 > 0.6)
        - BUY/SELL 信号需要更高一致性
        """
        if not tower_votes:
            return {'agreed': False, 'signal': 'HOLD', 'score': 0}
        
        # 按信号分组
        buy_votes = [v for v in tower_votes if v.signal == 'BUY']
        sell_votes = [v for v in tower_votes if v.signal == 'SELL']
        hold_votes = [v for v in tower_votes if v.signal == 'HOLD']
        
        # 计算各信号权重和
        buy_weight = sum(v.weight for v in buy_votes)
        sell_weight = sum(v.weight for v in sell_votes)
        hold_weight = sum(v.weight for v in hold_votes)
        
        # 找出主导信号
        signals = {
            'BUY': buy_weight,
            'SELL': sell_weight,
            'HOLD': hold_weight
        }
        
        max_signal = max(signals, key=signals.get)
        max_weight = signals[max_signal]
        
        # 一致性检查
        # V6.0: 要求权重和 > 0.6 才认为一致
        agreed = max_weight >= self.agreement_threshold
        
        # 特殊情况：如果有塔强烈反对 (权重>0.4 且信号相反)，则 HOLD
        if max_signal in ['BUY', 'SELL']:
            opposite = 'SELL' if max_signal == 'BUY' else 'BUY'
            opposite_votes = [v for v in tower_votes if v.signal == opposite]
            opposite_weight = sum(v.weight for v in opposite_votes)
            
            if opposite_weight > 0.4:
                print(f"[V6.0 过滤] 强烈反对信号：{opposite} ({opposite_weight:.2f})")
                return {'agreed': False, 'signal': 'HOLD', 'score': max_weight}
        
        return {
            'agreed': agreed,
            'signal': max_signal if agreed else 'HOLD',
            'score': max_weight
        }
    
    def _calc_weighted_confidence(self, tower_votes: list) -> float:
        """计算加权置信度"""
        if not tower_votes:
            return 0.5
        
        total_weight = sum(v.weight for v in tower_votes)
        if total_weight == 0:
            return 0.5
        
        weighted_sum = sum(v.confidence * v.weight for v in tower_votes)
        return weighted_sum / total_weight


def create_tower_votes(sequence_signal: str, sequence_conf: float,
                       factor_signal: str, factor_conf: float,
                       transformer_signal: str, transformer_conf: float,
                       weights: Dict[str, float]) -> list:
    """
    创建塔的投票列表
    
    Args:
        sequence_signal/conf: 时序塔信号/置信度
        factor_signal/conf: 因子塔信号/置信度
        transformer_signal/conf: Transformer 塔信号/置信度
        weights: 各塔权重
        
    Returns:
        [TowerVote, ...]
    """
    votes = []
    
    if weights.get('sequence', 0) > 0:
        votes.append(TowerVote(
            tower_name='sequence',
            signal=sequence_signal,
            confidence=sequence_conf,
            weight=weights.get('sequence', 0)
        ))
    
    if weights.get('factor', 0) > 0:
        votes.append(TowerVote(
            tower_name='factor',
            signal=factor_signal,
            confidence=factor_conf,
            weight=weights.get('factor', 0)
        ))
    
    if weights.get('transformer', 0) > 0:
        votes.append(TowerVote(
            tower_name='transformer',
            signal=transformer_signal,
            confidence=transformer_conf,
            weight=weights.get('transformer', 0)
        ))
    
    return votes


# 全局过滤器实例
FILTER = PredictionFilter()


def filter_prediction(tower_votes: list, base_signal: str, base_confidence: float) -> Tuple[str, float]:
    """便捷函数：过滤预测"""
    return FILTER.filter(tower_votes, base_signal, base_confidence)
