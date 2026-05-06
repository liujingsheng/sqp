"""
因子塔 V6.0 - 精简核心因子版
从 50+ 因子精简到 10 个核心因子，减少噪音
"""

import numpy as np
import pandas as pd
from typing import Dict, List


class FactorTowerV6:
    """多因子预测塔 - V6.0 精简版 (10 个核心因子)"""
    
    def __init__(self):
        self.factor_weights = {
            'value': 0.25,      # 估值因子
            'momentum': 0.30,   # 动量因子 (最重要)
            'quality': 0.20,    # 质量因子
            'technical': 0.25,  # 技术因子
        }
    
    def predict(self, df: pd.DataFrame) -> tuple:
        """
        因子预测
        
        Returns:
            (signal, confidence, contributions)
        """
        if len(df) < 20:
            return 'HOLD', 0.5, {}
        
        # 计算各因子
        value_factors = self._calc_value_factors(df)
        momentum_factors = self._calc_momentum_factors(df)
        quality_factors = self._calc_quality_factors(df)
        technical_factors = self._calc_technical_factors(df)
        
        # 因子评分
        value_score = value_factors.get('score', 0.5)
        momentum_score = momentum_factors.get('score', 0.5)
        quality_score = quality_factors.get('score', 0.5)
        technical_score = technical_factors.get('score', 0.5)
        
        # 加权综合评分
        total_score = (
            value_score * self.factor_weights['value'] +
            momentum_score * self.factor_weights['momentum'] +
            quality_score * self.factor_weights['quality'] +
            technical_score * self.factor_weights['technical']
        )
        
        # 生成信号
        if total_score > 0.60:
            signal = 'BUY'
            confidence = min(total_score, 0.85)
        elif total_score < 0.40:
            signal = 'SELL'
            confidence = min(1 - total_score, 0.85)
        else:
            signal = 'HOLD'
            confidence = 0.5 + abs(total_score - 0.5) * 0.5
        
        contributions = {
            'value': {'score': value_score, 'weight': self.factor_weights['value']},
            'momentum': {'score': momentum_score, 'weight': self.factor_weights['momentum']},
            'quality': {'score': quality_score, 'weight': self.factor_weights['quality']},
            'technical': {'score': technical_score, 'weight': self.factor_weights['technical']},
        }
        
        return signal, confidence, contributions
    
    def _calc_value_factors(self, df: pd.DataFrame) -> Dict:
        """
        估值因子 - 超跌反弹逻辑
        核心：相对位置判断
        """
        recent_close = df['close'].iloc[-1]
        
        # 相对 20 日位置
        avg_20 = df['close'].iloc[-20:].mean() if len(df) >= 20 else recent_close
        position_20 = recent_close / avg_20 if avg_20 > 0 else 1
        
        # 相对 60 日位置
        avg_60 = df['close'].iloc[-60:].mean() if len(df) >= 60 else avg_20
        position_60 = recent_close / avg_60 if avg_60 > 0 else 1
        
        # 超跌反弹：位置越低，反弹概率越高
        value_score = 1 - (position_20 - 1) * 0.4 - (position_60 - 1) * 0.3
        value_score = np.clip(value_score, 0.2, 0.8)
        
        return {
            'score': value_score,
            'position_20d': position_20,
            'position_60d': position_60,
        }
    
    def _calc_momentum_factors(self, df: pd.DataFrame) -> Dict:
        """
        动量因子 - A 股反转 + 趋势
        核心：短期反转，中期趋势
        """
        close = df['close']
        
        # 5 日涨幅 (反转逻辑)
        mom_5 = close.iloc[-1] / close.iloc[-5] - 1 if len(df) >= 5 else 0
        
        # 20 日涨幅 (趋势逻辑)
        mom_20 = close.iloc[-1] / close.iloc[-20] - 1 if len(df) >= 20 else 0
        
        # A 股特征：短期反转，中期动量
        # 短期反转：5 日涨幅过大→回调
        reversal_5d = -mom_5 * 0.6
        
        # 中期趋势：20 日趋势延续
        trend_20d = mom_20 * 0.4
        
        # 综合动量信号
        momentum_signal = reversal_5d * 1.5 + trend_20d * 1.2
        momentum_score = 0.5 + momentum_signal
        
        return {
            'score': np.clip(momentum_score, 0.2, 0.8),
            'mom_5d': mom_5,
            'mom_20d': mom_20,
            'reversal_5d': reversal_5d,
            'trend_20d': trend_20d,
        }
    
    def _calc_quality_factors(self, df: pd.DataFrame) -> Dict:
        """
        质量因子 - 波动率 + 流动性
        核心：低波动 + 高流动性 = 高质量
        """
        returns = df['close'].pct_change().dropna()
        
        # 波动率 (越低越好)
        volatility = returns.std()
        vol_score = 1 / (1 + volatility * 10)
        
        # 流动性 (成交量)
        avg_volume = df['volume'].iloc[-20:].mean() if len(df) >= 20 else df['volume'].mean()
        liq_score = min(avg_volume / 10000000, 1)  # 1000 万为基准
        
        # 趋势稳定性
        if len(df) >= 20:
            ma20 = df['close'].iloc[-20:].mean()
            trend_stability = 1 - abs(df['close'].iloc[-1] - ma20) / ma20
        else:
            trend_stability = 0.5
        
        # 综合质量评分
        quality_score = vol_score * 0.5 + liq_score * 0.3 + trend_stability * 0.2
        
        return {
            'score': np.clip(quality_score, 0.2, 0.8),
            'volatility': volatility,
            'liquidity': liq_score,
            'trend_stability': trend_stability,
        }
    
    def _calc_technical_factors(self, df: pd.DataFrame) -> Dict:
        """
        技术因子 - 精简版 (3 个核心指标)
        核心：MACD + RSI + 均线
        """
        close = df['close']
        
        # 1. MACD (简化版)
        if len(df) >= 26:
            ema12 = close.ewm(span=12, adjust=False).mean()
            ema26 = close.ewm(span=26, adjust=False).mean()
            macd = ema12 - ema26
            macd_signal = 0.6 if macd.iloc[-1] > 0 else 0.4
        else:
            macd_signal = 0.5
        
        # 2. RSI (简化版)
        if len(df) >= 14:
            delta = close.diff()
            gain = delta.where(delta > 0, 0).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / (loss + 1e-10)
            rsi = 100 - (100 / (1 + rs))
            
            # RSI 信号
            if rsi.iloc[-1] < 30:
                rsi_signal = 0.7  # 超卖
            elif rsi.iloc[-1] > 70:
                rsi_signal = 0.3  # 超买
            else:
                rsi_signal = 0.5
        else:
            rsi_signal = 0.5
        
        # 3. 均线排列
        if len(df) >= 20:
            ma5 = close.iloc[-5:].mean()
            ma20 = close.iloc[-20:].mean()
            
            if ma5 > ma20 * 1.02:
                ma_signal = 0.6  # 多头
            elif ma5 < ma20 * 0.98:
                ma_signal = 0.4  # 空头
            else:
                ma_signal = 0.5
        else:
            ma_signal = 0.5
        
        # 综合技术评分
        technical_score = (macd_signal + rsi_signal + ma_signal) / 3
        
        return {
            'score': np.clip(technical_score, 0.2, 0.8),
            'macd_signal': macd_signal,
            'rsi_signal': rsi_signal,
            'ma_signal': ma_signal,
        }
