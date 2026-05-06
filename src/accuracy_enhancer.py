"""
准确率提升模块 V5.2 - 简化版
核心改进:
1. 置信度阈值动态调整
2. 预测结果后处理校准
3. 异常检测与过滤
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional


class AccuracyEnhancer:
    """准确率增强器（简化版）"""
    
    def __init__(self):
        # 置信度阈值（动态）
        self.base_threshold = 0.65  # V6.3: 0.80→0.65 平衡过滤
        
        # 异常检测参数
        self.zscore_threshold = 2.5
        
    def detect_anomalies(self, price_df) -> Tuple[bool, str]:
        """
        检测异常行情
        
        Returns:
            (is_anomaly, reason)
        """
        if len(price_df) < 20:
            return False, ''
        
        returns = price_df['close'].pct_change().dropna()
        
        # Z-Score 异常检测
        z_scores = np.abs((returns - returns.mean()) / (returns.std() + 1e-8))
        
        if z_scores.iloc[-1] > self.zscore_threshold:
            return True, f'Z-Score 异常 ({z_scores.iloc[-1]:.2f})'
        
        # 跳空检测
        if len(price_df) >= 2:
            gap = abs(price_df['close'].iloc[-1] - price_df['high'].iloc[-2]) / price_df['high'].iloc[-2]
            if gap > 0.05:
                return True, f'跳空 ({gap*100:.1f}%)'
        
        # 波动率异常
        recent_vol = returns.iloc[-10:].std()
        historical_vol = returns.iloc[:-10].std() if len(returns) > 20 else returns.std()
        
        if recent_vol > historical_vol * 2:
            return True, f'波动率异常 ({recent_vol*100:.1f}%)'
        
        return False, ''
    
    def post_process(self, signal: str, confidence: float, 
                     price_df, anomaly_detected: bool) -> Tuple[str, float]:
        """
        预测后处理
        
        规则：
        1. 异常行情 → 降低置信度或改为 HOLD
        2. 低置信度 + 无明确信号 → HOLD
        3. 信号强度检查
        """
        # 异常行情处理
        if anomaly_detected:
            if confidence < 0.7:
                return 'HOLD', max(confidence, 0.5)
            else:
                confidence *= 0.8  # 打 8 折
        
        # 置信度阈值检查
        if confidence < self.base_threshold:
            return 'HOLD', max(confidence, 0.4)
        
        # 信号强度检查
        if signal in ['BUY', 'SELL'] and confidence < 0.6:
            return 'HOLD', confidence
        
        return signal, round(confidence, 3)
    
    def enhance_prediction(self, signal: str, confidence: float, 
                          price_df) -> Tuple[str, float, Dict]:
        """
        完整增强预测流程
        
        1. 异常检测
        2. 后处理校准
        
        Args:
            signal: 原始信号
            confidence: 原始置信度
            price_df: 价格数据
            
        Returns:
            (enhanced_signal, enhanced_confidence, metadata)
        """
        metadata = {}
        
        # 1. 异常检测
        is_anomaly, anomaly_reason = self.detect_anomalies(price_df)
        metadata['anomaly'] = is_anomaly
        metadata['anomaly_reason'] = anomaly_reason
        
        if is_anomaly:
            print(f"[增强器] 检测到异常：{anomaly_reason}")
        
        # 2. 后处理
        final_signal, final_confidence = self.post_process(
            signal, confidence, price_df, is_anomaly
        )
        
        metadata['original_signal'] = signal
        metadata['original_confidence'] = confidence
        metadata['final_signal'] = final_signal
        metadata['final_confidence'] = final_confidence
        
        # 3. 计算市场波动率
        if len(price_df) >= 20:
            returns = price_df['close'].pct_change().dropna()
            metadata['market_vol'] = returns.iloc[-10:].std()
            metadata['threshold'] = self.base_threshold
        
        if signal != final_signal or abs(confidence - final_confidence) > 0.05:
            print(f"[增强器] {signal}→{final_signal} 置信度：{confidence:.2f}→{final_confidence:.2f}")
        
        return final_signal, final_confidence, metadata
