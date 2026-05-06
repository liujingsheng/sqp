"""
特征工程增强器 V5.3
添加技术指标、量价关系、市场联动等特征
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from pathlib import Path


class FeatureEnhancer:
    """特征增强器"""
    
    def __init__(self):
        # 技术指标参数
        self.ma_periods = [5, 10, 20, 60]
        self.rsi_period = 14
        self.bb_period = 20
        self.macd_fast = 12
        self.macd_slow = 26
        self.macd_signal = 9
        
    def add_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加所有特征
        
        Args:
            df: 原始价格数据 (必须有 open/high/close/volume 列)
            
        Returns:
            增强后的 DataFrame
        """
        df = df.copy()
        
        # 1. 均线系统
        df = self._add_moving_averages(df)
        
        # 2. MACD
        df = self._add_macd(df)
        
        # 3. RSI
        df = self._add_rsi(df)
        
        # 4. 布林带
        df = self._add_bollinger_bands(df)
        
        # 5. 量价关系
        df = self._add_volume_price(df)
        
        # 6. 动量指标
        df = self._add_momentum(df)
        
        # 7. 波动率指标
        df = self._add_volatility(df)
        
        # 8. 支撑阻力位
        df = self._add_support_resistance(df)
        
        # 清理 NaN
        df = df.dropna()
        
        return df
    
    def _add_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加均线系统"""
        for period in self.ma_periods:
            df[f'ma_{period}'] = df['close'].rolling(window=period).mean()
        
        # 均线排列
        if len(df) >= 60:
            ma5 = df['ma_5']
            ma10 = df['ma_10']
            ma20 = df['ma_20']
            ma60 = df['ma_60']
            
            # 多头排列：5>10>20>60
            df['ma_bullish'] = (ma5 > ma10) & (ma10 > ma20) & (ma20 > ma60)
            # 空头排列：5<10<20<60
            df['ma_bearish'] = (ma5 < ma10) & (ma10 < ma20) & (ma20 < ma60)
            # 金叉/死叉
            df['golden_cross'] = (ma5 > ma10) & (ma5.shift(1) <= ma10.shift(1))
            df['death_cross'] = (ma5 < ma10) & (ma5.shift(1) >= ma10.shift(1))
        
        # 价格相对均线位置
        df['price_vs_ma20'] = (df['close'] - df['ma_20']) / df['ma_20']
        df['price_vs_ma60'] = (df['close'] - df['ma_60']) / df['ma_60']
        
        return df
    
    def _add_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加 MACD 指标"""
        close = df['close']
        
        ema12 = close.ewm(span=self.macd_fast, adjust=False).mean()
        ema26 = close.ewm(span=self.macd_slow, adjust=False).mean()
        
        df['macd_dif'] = ema12 - ema26
        df['macd_dea'] = df['macd_dif'].ewm(span=self.macd_signal, adjust=False).mean()
        df['macd_bar'] = 2 * (df['macd_dif'] - df['macd_dea'])
        
        # MACD 信号
        df['macd_bullish'] = df['macd_bar'] > 0
        df['macd_bearish'] = df['macd_bar'] < 0
        df['macd_golden'] = (df['macd_dif'] > df['macd_dea']) & (df['macd_dif'].shift(1) <= df['macd_dea'].shift(1))
        df['macd_death'] = (df['macd_dif'] < df['macd_dea']) & (df['macd_dif'].shift(1) >= df['macd_dea'].shift(1))
        
        # MACD 背离检测 (简化版)
        df['macd_divergence'] = 0
        if len(df) >= 10:
            # 价格创新高但 MACD 没创新高 → 顶背离
            price_high = df['close'].rolling(10).max()
            macd_high = df['macd_dif'].rolling(10).max()
            df.loc[(df['close'] >= price_high.shift(1)) & (df['macd_dif'] < macd_high.shift(1)), 'macd_divergence'] = -1
            
            # 价格创新低但 MACD 没创新低 → 底背离
            price_low = df['close'].rolling(10).min()
            macd_low = df['macd_dif'].rolling(10).min()
            df.loc[(df['close'] <= price_low.shift(1)) & (df['macd_dif'] > macd_low.shift(1)), 'macd_divergence'] = 1
        
        return df
    
    def _add_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加 RSI 指标"""
        delta = df['close'].diff()
        
        gain = delta.where(delta > 0, 0).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # RSI 信号
        df['rsi_oversold'] = df['rsi'] < 30
        df['rsi_overbought'] = df['rsi'] > 70
        df['rsi_neutral'] = (df['rsi'] >= 30) & (df['rsi'] <= 70)
        
        return df
    
    def _add_bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加布林带"""
        df['bb_mid'] = df['close'].rolling(window=self.bb_period).mean()
        bb_std = df['close'].rolling(window=self.bb_period).std()
        
        df['bb_upper'] = df['bb_mid'] + 2 * bb_std
        df['bb_lower'] = df['bb_mid'] - 2 * bb_std
        
        # 布林带位置
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)
        
        # 布林带宽度
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid']
        
        # 突破信号
        df['bb_break_upper'] = df['close'] > df['bb_upper']
        df['bb_break_lower'] = df['close'] < df['bb_lower']
        
        return df
    
    def _add_volume_price(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加量价关系"""
        # 成交量均线
        df['volume_ma5'] = df['volume'].rolling(window=5).mean()
        df['volume_ma20'] = df['volume'].rolling(window=20).mean()
        
        # 量比
        df['volume_ratio'] = df['volume'] / (df['volume_ma5'] + 1e-10)
        
        # 放量/缩量
        df['volume_surge'] = df['volume_ratio'] > 2.0
        df['volume_shrink'] = df['volume_ratio'] < 0.5
        
        # 量价配合
        price_change = df['close'].pct_change()
        df['volume_price_up'] = (price_change > 0) & (df['volume'] > df['volume_ma5'])
        df['volume_price_down'] = (price_change < 0) & (df['volume'] > df['volume_ma5'])
        
        # 资金流 (简化版 OBV)
        df['obv'] = (np.sign(price_change) * df['volume']).cumsum()
        df['obv_ma5'] = df['obv'].rolling(window=5).mean()
        
        return df
    
    def _add_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加动量指标"""
        # ROC (Rate of Change)
        for period in [5, 10, 20]:
            df[f'roc_{period}'] = df['close'].pct_change(periods=period) * 100
        
        # 动量
        df['momentum_10'] = df['close'] - df['close'].shift(10)
        df['momentum_20'] = df['close'] - df['close'].shift(20)
        
        # 加速度
        df['momentum_accel'] = df['momentum_10'] - df['momentum_10'].shift(5)
        
        return df
    
    def _add_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加波动率指标"""
        # 历史波动率
        returns = df['close'].pct_change()
        df['volatility_5'] = returns.rolling(window=5).std()
        df['volatility_20'] = returns.rolling(window=20).std()
        
        # 波动率比率 (当前 vs 历史)
        df['volatility_ratio'] = df['volatility_5'] / (df['volatility_20'] + 1e-10)
        
        # ATR (简化版)
        df['atr'] = (df['high'] - df['low']).rolling(window=14).mean()
        df['atr_ratio'] = df['atr'] / df['close']
        
        return df
    
    def _add_support_resistance(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加支撑阻力位"""
        # 近期高低点
        df['high_20'] = df['high'].rolling(window=20).max()
        df['low_20'] = df['low'].rolling(window=20).min()
        df['high_60'] = df['high'].rolling(window=60).max()
        df['low_60'] = df['low'].rolling(window=60).min()
        
        # 相对位置
        df['position_in_range'] = (df['close'] - df['low_20']) / (df['high_20'] - df['low_20'] + 1e-10)
        
        # 突破信号
        df['break_resistance'] = df['close'] > df['high_20'].shift(1)
        df['break_support'] = df['close'] < df['low_20'].shift(1)
        
        return df
    
    def get_feature_importance(self, df: pd.DataFrame, target_col: str = 'future_return_5') -> Dict[str, float]:
        """
        计算特征重要性 (基于相关性)
        
        Args:
            df: 特征 DataFrame
            target_col: 目标列名
            
        Returns:
            特征重要性字典
        """
        if target_col not in df.columns:
            return {}
        
        correlations = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col != target_col:
                corr = df[col].corr(df[target_col])
                if not np.isnan(corr):
                    correlations[col] = abs(corr)
        
        # 排序
        sorted_corr = dict(sorted(correlations.items(), key=lambda x: x[1], reverse=True))
        
        return sorted_corr


def create_future_target(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """
    创建未来收益目标列
    
    Args:
        df: 价格数据
        horizon: 预测周期 (天)
        
    Returns:
        添加目标列的 DataFrame
    """
    df = df.copy()
    
    # 未来 N 天收益率
    df['future_return_5'] = df['close'].shift(-horizon) / df['close'] - 1
    
    # 方向标签 (1=涨，0=跌)
    df['future_direction'] = (df['future_return_5'] > 0).astype(int)
    
    # 强度标签 (1=大涨，0=震荡，-1=大跌)
    df['future_category'] = 0
    df.loc[df['future_return_5'] > 0.03, 'future_category'] = 1   # >3% 大涨
    df.loc[df['future_return_5'] < -0.03, 'future_category'] = -1  # <-3% 大跌
    
    return df
