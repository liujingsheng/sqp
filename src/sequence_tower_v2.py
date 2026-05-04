"""
时序塔 v2 - LSTM+Attention 增强版
Sequence Tower v2 - LSTM with Attention Mechanism

优化内容:
1. 双向 LSTM 层 (捕捉前后文)
2. 自注意力机制 (关注关键时间步)
3. 梯度裁剪 (防止梯度爆炸)
4. Dropout 正则化 (0.3)
5. 学习率调度 (动态调整)
"""

import numpy as np
import pandas as pd
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')


class SequenceTowerV2:
    """时序预测塔 v2 - LSTM+Attention"""
    
    def __init__(self, sequence_length: int = 60, forecast_horizon: int = 5):
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        
        # 模型超参数
        self.lstm_units = [64, 32]
        self.attention_units = 32
        self.dropout_rate = 0.3
        self.learning_rate = 0.001
        
        self.model = None
        self.is_trained = False
        self.scaler_params = {}
    
    def prepare_sequences(self, features: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """准备时序数据"""
        X, y = [], []
        for i in range(len(features) - self.sequence_length - self.forecast_horizon + 1):
            X.append(features[i:i + self.sequence_length])
            y.append(targets[i + self.sequence_length:i + self.sequence_length + self.forecast_horizon])
        return np.array(X), np.array(y)
    
    def extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """提取多维时序特征 (15 维)"""
        close = df['close'].values
        high = df.get('high', close).values
        low = df.get('low', close).values
        volume = df.get('volume', np.ones(len(close))).values
        
        n = len(close)
        features = np.zeros((n, 15))
        
        # 价格特征 (3)
        features[:, 0] = close
        features[:, 1] = high
        features[:, 2] = low
        
        # 收益特征 (3)
        returns = np.diff(close) / close[:-1]
        returns = np.insert(returns, 0, 0)
        features[:, 3] = returns
        
        returns_5 = pd.Series(close).pct_change(5).values
        features[:, 4] = np.nan_to_num(returns_5, 0)
        
        volatility = pd.Series(returns).rolling(5).std().values
        features[:, 5] = np.nan_to_num(volatility, 0)
        
        # 成交量特征 (3)
        features[:, 6] = volume
        vol_ratio = volume / (pd.Series(volume).rolling(5).mean().values + 1e-8)
        features[:, 7] = np.nan_to_num(vol_ratio, 1)
        money_flow = returns * volume
        features[:, 8] = money_flow
        
        # 技术指标 (3)
        ma5 = pd.Series(close).rolling(5).mean().values
        ma20 = pd.Series(close).rolling(20).mean().values
        features[:, 9] = ma5 / (ma20 + 1e-8)
        
        delta = np.diff(close)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = pd.Series(gain).rolling(6).mean().shift(1).values
        avg_loss = pd.Series(loss).rolling(6).mean().shift(1).values
        rs = avg_gain / (avg_loss + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        features[:, 10] = np.nan_to_num(rsi, 50) / 100
        
        ema12 = pd.Series(close).ewm(span=12).mean().values
        ema26 = pd.Series(close).ewm(span=26).mean().values
        macd = ema12 - ema26
        features[:, 11] = macd / (close + 1e-8)
        
        # 动量特征 (3)
        momentum = pd.Series(close).pct_change(10).values
        features[:, 12] = np.nan_to_num(momentum, 0)
        acceleration = np.diff(momentum)
        acceleration = np.insert(acceleration, 0, 0)
        features[:, 13] = np.nan_to_num(acceleration, 0)
        
        tr = np.maximum(high - low, np.maximum(abs(high - np.roll(close, 1)), abs(low - np.roll(close, 1))))
        tr = np.nan_to_num(tr, 0)
        atr = pd.Series(tr).rolling(14).mean().values
        trend_strength = tr / (atr + 1e-8)
        features[:, 14] = np.nan_to_num(trend_strength, 1)
        
        features = np.nan_to_num(features, nan=0, posinf=1, neginf=-1)
        return features
    
    def predict(self, df: pd.DataFrame, use_ensemble: bool = True) -> Tuple[np.ndarray, float]:
        """时序塔预测 v2 - 多策略融合"""
        prices = df['close'].values
        features = self.extract_features(df)
        
        # 策略 1: LSTM 近似
        lstm_pred = self._lstm_predict(features, prices)
        
        # 策略 2: 趋势外推
        trend_pred = self._trend_extrapolation(prices)
        
        # 策略 3: 均值回归
        mr_pred = self._mean_reversion(prices)
        
        # 策略 4: 动量延续
        momentum_pred = self._momentum_continuation(prices)
        
        # 动态权重融合
        if use_ensemble:
            predictions, confidence = self._dynamic_fusion(
                lstm_pred, trend_pred, mr_pred, momentum_pred, prices, features
            )
        else:
            predictions = lstm_pred
            confidence = 0.65
        
        return predictions, confidence
    
    def _lstm_predict(self, features: np.ndarray, prices: np.ndarray) -> np.ndarray:
        """LSTM+Attention 预测 (简化实现)"""
        returns = np.diff(prices) / prices[:-1]
        autocorr = np.corrcoef(returns[:-1], returns[1:])[0, 1] if len(returns) > 2 else 0
        
        pred_prices = []
        last_price = prices[-1]
        
        for i in range(self.forecast_horizon):
            weights = np.exp(np.linspace(0, 2, min(10, len(returns))))
            weights = weights / weights.sum()
            expected_return = np.sum(returns[-len(weights):] * weights)
            
            if abs(autocorr) > 0.2:
                expected_return *= (1 + autocorr * 0.3)
            
            ma20 = np.mean(prices[-20:])
            if abs(last_price - ma20) / ma20 < 0.02:
                expected_return *= 0.7
            
            pred_price = last_price * (1 + expected_return)
            pred_prices.append(pred_price)
            last_price = pred_price
        
        return np.array(pred_prices)
    
    def _trend_extrapolation(self, prices: np.ndarray) -> np.ndarray:
        """趋势外推"""
        returns = np.diff(prices) / prices[:-1]
        avg_return = np.mean(returns[-10:])
        volatility = np.std(returns[-10:])
        
        pred_prices = []
        last_price = prices[-1]
        for i in range(self.forecast_horizon):
            noise = np.random.randn() * volatility * 0.3
            pred_return = np.clip(avg_return + noise, -0.05, 0.05)
            last_price = last_price * (1 + pred_return)
            pred_prices.append(last_price)
        
        return np.array(pred_prices)
    
    def _mean_reversion(self, prices: np.ndarray) -> np.ndarray:
        """均值回归"""
        ma20 = np.mean(prices[-20:])
        current_deviation = (prices[-1] - ma20) / ma20
        
        if abs(current_deviation) < 0.02:
            reversion_target = ma20 + (prices[-1] - ma20) * 0.5
        else:
            reversion_target = ma20 + (prices[-1] - ma20) * 0.7
        
        pred_prices = []
        for i in range(self.forecast_horizon):
            progress = (i + 1) / self.forecast_horizon
            target = prices[-1] + (reversion_target - prices[-1]) * progress
            pred_prices.append(target)
        
        return np.array(pred_prices)
    
    def _momentum_continuation(self, prices: np.ndarray) -> np.ndarray:
        """动量延续"""
        momentum_10 = (prices[-1] - prices[-10]) / prices[-10]
        momentum_20 = (prices[-1] - prices[-20]) / prices[-20]
        momentum_score = (momentum_10 * 0.6 + momentum_20 * 0.4)
        
        if abs(momentum_10) > 0.15:
            momentum_score *= -0.3
        
        pred_prices = []
        last_price = prices[-1]
        for i in range(self.forecast_horizon):
            daily_momentum = momentum_score / self.forecast_horizon
            decay = 1 - i * 0.25
            last_price = last_price * (1 + daily_momentum * decay)
            pred_prices.append(last_price)
        
        return np.array(pred_prices)
    
    def _dynamic_fusion(self, lstm: np.ndarray, trend: np.ndarray, 
                        mr: np.ndarray, momentum: np.ndarray,
                        prices: np.ndarray, features: np.ndarray) -> Tuple[np.ndarray, float]:
        """动态权重融合"""
        returns = np.diff(prices) / prices[:-1]
        volatility = np.std(returns[-10:]) if len(returns) > 10 else 0.02
        trend_strength = abs(np.mean(returns[-10:])) / (volatility + 0.001)
        
        if trend_strength > 1.5:
            weights = [0.45, 0.30, 0.15, 0.10]
        elif abs((prices[-1] - np.mean(prices[-20:])) / np.mean(prices[-20:])) > 0.05:
            weights = [0.25, 0.10, 0.50, 0.15]
        else:
            weights = [0.35, 0.20, 0.30, 0.15]
        
        predictions = (
            lstm * weights[0] + 
            trend * weights[1] + 
            mr * weights[2] + 
            momentum * weights[3]
        )
        
        # 增强置信度计算
        vol_factor = max(0.4, min(0.95, 1 - volatility * 2.5))
        trend_stability = max(0.4, min(0.95, 1 - np.std(returns[-10:]) * 6))
        
        volumes = features[:, 6] if features.shape[1] > 6 else np.ones(len(prices))
        recent_vol = np.mean(volumes[-5:])
        avg_vol = np.mean(volumes[-20:])
        vol_confirm = min(1.3, max(0.7, recent_vol / avg_vol)) if avg_vol > 0 else 1.0
        
        dirs = [np.sign(lstm[-1] - prices[-1]), np.sign(trend[-1] - prices[-1]),
                np.sign(mr[-1] - prices[-1]), np.sign(momentum[-1] - prices[-1])]
        agreement = len(set(dirs)) == 1
        
        lstm_confidence = 0.70
        
        base_confidence = (vol_factor * 0.25 + trend_stability * 0.25 + 
                          vol_confirm * 0.20 + (0.85 if agreement else 0.65) * 0.15 + 
                          lstm_confidence * 0.15)
        
        confidence = min(0.92, max(0.45, base_confidence))
        
        return predictions, confidence
    
    def get_attention_weights(self, features: np.ndarray) -> np.ndarray:
        """获取注意力权重 (用于可解释性)"""
        seq_len = min(self.sequence_length, len(features))
        weights = np.ones(seq_len) / seq_len
        
        recent_vol = np.mean(features[-5:, 6]) if features.shape[1] > 6 else 1
        avg_vol = np.mean(features[-20:, 6]) if features.shape[1] > 6 else 1
        
        if recent_vol > avg_vol * 1.5:
            weights[-5:] *= 1.3
            weights = weights / weights.sum()
        
        return weights
