"""
特征工程模块 - 提取量化因子和技术指标
Phase 1 增强版：多时间周期特征 + 资金流特征 + 市场状态特征
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple


class FeatureEngineer:
    """特征工程器 - 提取股票特征（Phase 1 增强版）"""
    
    def __init__(self):
        self.feature_names = []
        self.multi_period_features = {}
    
    def extract_features(self, df: pd.DataFrame, multi_period_data: Optional[Dict[str, pd.DataFrame]] = None) -> Dict[str, float]:
        """
        从 DataFrame 中提取特征（Phase 1 增强版）
        
        Args:
            df: 包含 OHLCV 数据的 DataFrame
            multi_period_data: 多时间周期数据 {period: DataFrame}
            
        Returns:
            特征字典
        """
        features = {}
        
        # 1. 技术指标特征
        features.update(self._extract_technical_features(df))
        
        # 2. 统计特征
        features.update(self._extract_statistical_features(df))
        
        # 3. 动量特征
        features.update(self._extract_momentum_features(df))
        
        # 4. 波动率特征
        features.update(self._extract_volatility_features(df))
        
        # 5. 成交量特征
        features.update(self._extract_volume_features(df))
        
        # 6. Phase 1 新增：多时间周期共振特征
        if multi_period_data:
            features.update(self._extract_multi_period_features(multi_period_data))
        
        # 7. Phase 1 新增：资金流特征
        features.update(self._extract_cashflow_features(df))
        
        # 8. Phase 1 新增：市场状态特征
        features.update(self._extract_market_state_features(df))
        
        # 9. Phase 6 新增：高级技术指标特征
        features.update(self._extract_advanced_technical_features(df))
        
        return features
    
    def _extract_technical_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """提取技术指标特征"""
        features = {}
        
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']
        
        # MA 均线
        for period in [5, 10, 20, 60]:
            ma = close.rolling(window=period).mean()
            features[f'ma_{period}'] = ma.iloc[-1] if len(ma) > 0 else 0
            features[f'ma_{period}_ratio'] = close.iloc[-1] / ma.iloc[-1] - 1 if len(ma) > 0 and ma.iloc[-1] != 0 else 0
        
        # MACD
        exp1 = close.ewm(span=12, adjust=False).mean()
        exp2 = close.ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        features['macd'] = macd.iloc[-1] if len(macd) > 0 else 0
        features['macd_signal'] = signal.iloc[-1] if len(signal) > 0 else 0
        features['macd_hist'] = (macd - signal).iloc[-1] if len(macd) > 0 else 0
        
        # RSI
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        if len(loss) > 0 and loss.iloc[-1] != 0:
            rs = gain.iloc[-1] / loss.iloc[-1]
            features['rsi'] = 100 - (100 / (1 + rs))
        else:
            features['rsi'] = 50
        
        # KDJ
        low_9 = low.rolling(window=9).min()
        high_9 = high.rolling(window=9).max()
        if len(high_9) > 0 and (high_9.iloc[-1] - low_9.iloc[-1]) != 0:
            rsv = (close.iloc[-1] - low_9.iloc[-1]) / (high_9.iloc[-1] - low_9.iloc[-1]) * 100
            features['kdj_k'] = rsv
            features['kdj_d'] = rsv * 2 / 3 + 50 / 3  # 简化计算
        else:
            features['kdj_k'] = 50
            features['kdj_d'] = 50
        
        # BOLL 布林带
        middle = close.rolling(window=20).mean()
        std = close.rolling(window=20).std()
        upper = middle + 2 * std
        lower = middle - 2 * std
        if len(upper) > 0 and (upper.iloc[-1] - lower.iloc[-1]) != 0:
            features['boll_position'] = (close.iloc[-1] - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1])
        else:
            features['boll_position'] = 0.5
        
        return features
    
    def _extract_statistical_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """提取统计特征"""
        features = {}
        close = df['close']
        
        # 收益率
        returns = close.pct_change()
        features['return_1d'] = returns.iloc[-1] if len(returns) > 1 else 0
        features['return_5d'] = (close.iloc[-1] / close.iloc[-5] - 1) if len(close) >= 5 else 0
        features['return_10d'] = (close.iloc[-1] / close.iloc[-10] - 1) if len(close) >= 10 else 0
        features['return_20d'] = (close.iloc[-1] / close.iloc[-20] - 1) if len(close) >= 20 else 0
        
        # 偏度和峰度
        if len(returns) > 10:
            features['skewness'] = returns.dropna().skew()
            features['kurtosis'] = returns.dropna().kurtosis()
        else:
            features['skewness'] = 0
            features['kurtosis'] = 3
        
        return features
    
    def _extract_momentum_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """提取动量特征"""
        features = {}
        close = df['close']
        
        # 价格动量
        for period in [3, 5, 10, 20]:
            features[f'momentum_{period}'] = close.iloc[-1] - close.iloc[-period] if len(close) >= period else 0
        
        # 加速度
        if len(close) >= 6:
            mom_3 = close.iloc[-1] - close.iloc[-3]
            mom_3_prev = close.iloc[-4] - close.iloc[-7] if len(close) >= 7 else mom_3
            features['acceleration'] = mom_3 - mom_3_prev
        else:
            features['acceleration'] = 0
        
        return features
    
    def _extract_volatility_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """提取波动率特征"""
        features = {}
        close = df['close']
        high = df['high']
        low = df['low']
        
        # 历史波动率
        returns = close.pct_change()
        for period in [5, 10, 20, 60]:
            features[f'volatility_{period}'] = returns.rolling(window=period).std().iloc[-1] * np.sqrt(252) if len(returns) >= period else 0
        
        # ATR (平均真实波幅)
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        features['atr'] = tr.rolling(window=14).mean().iloc[-1] if len(tr) >= 14 else 0
        
        # 振幅
        if len(close) > 0 and close.iloc[-1] != 0:
            features['amplitude'] = (high.iloc[-1] - low.iloc[-1]) / close.iloc[-1]
        else:
            features['amplitude'] = 0
        
        return features
    
    def _extract_volume_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """提取成交量特征"""
        features = {}
        volume = df['volume']
        close = df['close']
        
        # 成交量均线
        for period in [5, 10, 20]:
            vol_ma = volume.rolling(window=period).mean()
            features[f'volume_ma_{period}'] = vol_ma.iloc[-1] if len(vol_ma) > 0 else 0
            features[f'volume_ratio_{period}'] = volume.iloc[-1] / vol_ma.iloc[-1] if len(vol_ma) > 0 and vol_ma.iloc[-1] != 0 else 1
        
        # OBV (能量潮)
        direction = np.sign(close.diff())
        obv = (volume * direction).cumsum()
        features['obv'] = obv.iloc[-1] if len(obv) > 0 else 0
        features['obv_change'] = obv.iloc[-1] - obv.iloc[-5] if len(obv) >= 5 else 0
        
        # 量价关系
        price_change = close.iloc[-1] - close.iloc[-2] if len(close) >= 2 else 0
        volume_ma = volume.rolling(window=5).mean().iloc[-1] if len(volume) >= 5 else volume.iloc[-1]
        volume_change = volume.iloc[-1] - volume_ma
        if (price_change > 0 and volume_change > 0) or (price_change < 0 and volume_change < 0):
            features['price_volume_correlation'] = 1
        else:
            features['price_volume_correlation'] = -1
        
        return features
    
    def _extract_multi_period_features(self, multi_period_data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
        """
        Phase 1 新增：多时间周期共振特征
        
        分析日线、周线、月线的趋势一致性
        """
        features = {}
        
        # 获取各周期的收盘价
        periods = ['daily', 'weekly', 'monthly']
        close_prices = {}
        ma_trends = {}
        
        for period in periods:
            if period in multi_period_data and len(multi_period_data[period]) > 0:
                df = multi_period_data[period]
                close_prices[period] = df['close'].iloc[-1]
                
                # 计算各周期的 MA 趋势
                ma5 = df['close'].rolling(window=5).mean().iloc[-1] if len(df) >= 5 else df['close'].iloc[-1]
                ma10 = df['close'].rolling(window=10).mean().iloc[-1] if len(df) >= 10 else ma5
                ma20 = df['close'].rolling(window=20).mean().iloc[-1] if len(df) >= 20 else ma10
                
                # MA 多头排列：MA5 > MA10 > MA20
                if ma5 > ma10 > ma20:
                    ma_trends[period] = 1  # 多头
                elif ma5 < ma10 < ma20:
                    ma_trends[period] = -1  # 空头
                else:
                    ma_trends[period] = 0  # 震荡
            else:
                close_prices[period] = None
                ma_trends[period] = 0
        
        # 多周期共振评分
        if all(v is not None for v in close_prices.values()):
            # 趋势一致性：三个周期方向一致得高分
            trend_sum = sum(ma_trends.values())
            features['multi_period_resonance'] = abs(trend_sum) / 3.0  # 0-1 之间，1 表示完全共振
            features['multi_period_direction'] = np.sign(trend_sum)  # 1: 多头共振，-1: 空头共振，0: 混乱
        else:
            features['multi_period_resonance'] = 0
            features['multi_period_direction'] = 0
        
        # 各周期相对强度
        if close_prices['daily'] and close_prices['weekly']:
            features['daily_vs_weekly'] = close_prices['daily'] / close_prices['weekly'] - 1
        else:
            features['daily_vs_weekly'] = 0
        
        if close_prices['weekly'] and close_prices['monthly']:
            features['weekly_vs_monthly'] = close_prices['weekly'] / close_prices['monthly'] - 1
        else:
            features['weekly_vs_monthly'] = 0
        
        # 周期动量一致性
        momentum_scores = []
        for period in periods:
            if period in multi_period_data and len(multi_period_data[period]) >= 5:
                df = multi_period_data[period]
                mom = df['close'].iloc[-1] / df['close'].iloc[-5] - 1
                momentum_scores.append(np.sign(mom))
        
        if len(momentum_scores) == 3:
            features['momentum_consistency'] = 1 if len(set(momentum_scores)) == 1 else 0  # 动量是否一致
        else:
            features['momentum_consistency'] = 0
        
        return features
    
    def _extract_cashflow_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Phase 1 新增：资金流特征
        
        通过价量关系推断资金流向
        """
        features = {}
        
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']
        
        # 1. 资金流向指标 (MFI 简化版)
        typical_price = (high + low + close) / 3
        money_flow = typical_price * volume
        
        # 计算正负资金流
        delta = typical_price.diff()
        positive_flow = (money_flow * (delta > 0)).rolling(window=14).sum()
        negative_flow = (money_flow * (delta < 0)).rolling(window=14).sum()
        
        if len(negative_flow) > 0 and negative_flow.iloc[-1] != 0:
            money_ratio = positive_flow.iloc[-1] / negative_flow.iloc[-1]
            features['mfi'] = 100 - (100 / (1 + money_ratio))
        else:
            features['mfi'] = 50
        
        # 2. 主力资金流向（大单推断）
        # 假设：大涨 + 放量 = 主力流入；大跌 + 放量 = 主力流出
        price_change = close.pct_change()
        volume_change = volume.pct_change()
        
        # 大单流入信号：涨幅>3% 且 量比>1.5
        vol_ma5 = volume.rolling(5).mean()
        large_buy_signal = ((price_change > 0.03) & (volume / vol_ma5 > 1.5)).astype(int)
        large_buy = large_buy_signal.rolling(5).sum()
        features['large_buy_days'] = float(large_buy.iloc[-1]) if len(large_buy) > 0 else 0.0
        
        # 大单流出信号：跌幅>3% 且 量比>1.5
        large_sell_signal = ((price_change < -0.03) & (volume / vol_ma5 > 1.5)).astype(int)
        large_sell = large_sell_signal.rolling(5).sum()
        features['large_sell_days'] = float(large_sell.iloc[-1]) if len(large_sell) > 0 else 0.0
        
        # 主力净流入强度
        features['net_large_flow'] = features['large_buy_days'] - features['large_sell_days']
        
        # 3. 量价背离检测
        recent_price_trend = (close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] if len(close) >= 5 else 0
        recent_volume_trend = (volume.iloc[-1] - volume.iloc[-5]) / volume.iloc[-5] if len(volume) >= 5 else 0
        
        if (recent_price_trend > 0 and recent_volume_trend < 0) or (recent_price_trend < 0 and recent_volume_trend > 0):
            features['price_volume_divergence'] = 1  # 存在背离
        else:
            features['price_volume_divergence'] = 0  # 正常
        
        # 4. 资金集中度（成交量分布）
        if len(volume) >= 20:
            recent_vol = volume.iloc[-5:].mean()
            prev_vol = volume.iloc[-20:-5].mean()
            features['volume_concentration'] = recent_vol / prev_vol if prev_vol != 0 else 1
        else:
            features['volume_concentration'] = 1
        
        return features
    
    def _extract_market_state_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Phase 1 新增：市场状态特征
        
        识别当前市场状态（牛市/熊市/震荡/高波动）
        """
        features = {}
        
        close = df['close']
        high = df['high']
        low = df['low']
        
        # 1. 趋势状态（基于 MA 排列）
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        ma120 = close.rolling(120).mean() if len(close) >= 120 else ma60
        
        current_price = close.iloc[-1]
        current_ma20 = ma20.iloc[-1] if len(ma20) > 0 else current_price
        current_ma60 = ma60.iloc[-1] if len(ma60) > 0 else current_ma20
        current_ma120 = ma120.iloc[-1] if len(ma120) > 0 else current_ma60
        
        # 牛市：价格在所有均线之上
        if current_price > current_ma20 > current_ma60 > current_ma120:
            features['market_state_bull'] = 1
            features['market_state_bear'] = 0
            features['market_state_range'] = 0
        # 熊市：价格在所有均线之下
        elif current_price < current_ma20 < current_ma60 < current_ma120:
            features['market_state_bull'] = 0
            features['market_state_bear'] = 1
            features['market_state_range'] = 0
        # 震荡：均线纠缠
        else:
            features['market_state_bull'] = 0
            features['market_state_bear'] = 0
            features['market_state_range'] = 1
        
        # 2. 波动率状态
        returns = close.pct_change()
        recent_vol = returns.iloc[-20:].std() if len(returns) >= 20 else 0
        long_vol = returns.iloc[-60:].std() if len(returns) >= 60 else recent_vol
        
        if recent_vol > long_vol * 1.5:
            features['high_volatility'] = 1  # 高波动状态
        else:
            features['high_volatility'] = 0
        
        features['volatility_regime'] = recent_vol / long_vol if long_vol != 0 else 1
        
        # 3. 趋势强度（ADX 简化版）
        if len(close) >= 14:
            tr1 = high - low
            tr2 = abs(high - close.shift())
            tr3 = abs(low - close.shift())
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = tr.rolling(14).mean()
            
            up_move = high - high.shift()
            down_move = low.shift() - low
            
            # 修复：使用 np.where 替代布尔运算
            plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0), index=up_move.index)
            minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0), index=down_move.index)
            
            plus_dm_mean = plus_dm.rolling(14).mean()
            minus_dm_mean = minus_dm.rolling(14).mean()
            
            atr_val = atr.iloc[-1] if len(atr) > 0 else 0
            if atr_val != 0:
                plus_di = 100 * (plus_dm_mean.iloc[-1] / atr_val) if len(plus_dm_mean) > 0 else 0
                minus_di = 100 * (minus_dm_mean.iloc[-1] / atr_val) if len(minus_dm_mean) > 0 else 0
            else:
                plus_di = 0
                minus_di = 0
            
            if (plus_di + minus_di) != 0:
                dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
            else:
                dx = 0
            features['trend_strength'] = float(dx)
        else:
            features['trend_strength'] = 0
        
        # 4. 超买超卖状态
        if len(close) >= 14:
            delta = close.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            if len(loss) > 0 and loss.iloc[-1] != 0:
                gain_val = float(gain.iloc[-1])
                loss_val = float(loss.iloc[-1])
                rs = gain_val / loss_val
                rsi = 100 - (100 / (1 + rs))
                features['overbought'] = 1 if rsi > 70 else 0
                features['oversold'] = 1 if rsi < 30 else 0
                features['rsi_level'] = float(rsi)
            else:
                features['overbought'] = 0
                features['oversold'] = 0
                features['rsi_level'] = 50.0
        else:
            features['overbought'] = 0
            features['oversold'] = 0
            features['rsi_level'] = 50.0
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """获取所有特征名称"""
        return self.feature_names
    
    def _extract_advanced_technical_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Phase 6 新增：高级技术指标特征
        
        包括：CCI、Williams %R、Aroon、Donchian Channel 等
        """
        features = {}
        
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']
        
        # 1. CCI (Commodity Channel Index)
        if len(close) >= 20:
            tp = (high + low + close) / 3
            ma_tp = tp.rolling(20).mean()
            mean_dev = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
            cci = (tp - ma_tp) / (0.015 * mean_dev)
            features['cci'] = float(cci.iloc[-1]) if len(cci) > 0 else 0.0
            features['cci_overbought'] = 1 if cci.iloc[-1] > 100 else 0
            features['cci_oversold'] = 1 if cci.iloc[-1] < -100 else 0
        else:
            features['cci'] = 0.0
            features['cci_overbought'] = 0
            features['cci_oversold'] = 0
        
        # 2. Williams %R
        if len(close) >= 14:
            highest_high = high.rolling(14).max()
            lowest_low = low.rolling(14).min()
            williams_r = -100 * (highest_high - close) / (highest_high - lowest_low)
            features['williams_r'] = float(williams_r.iloc[-1]) if len(williams_r) > 0 else -50.0
            features['williams_overbought'] = 1 if williams_r.iloc[-1] > -20 else 0
            features['williams_oversold'] = 1 if williams_r.iloc[-1] < -80 else 0
        else:
            features['williams_r'] = -50.0
            features['williams_overbought'] = 0
            features['williams_oversold'] = 0
        
        # 3. Aroon Indicator (趋势强度)
        if len(close) >= 25:
            period = 25
            # Aroon Up: (周期天数 - 最高点距今天数) / 周期天数 * 100
            # Aroon Down: (周期天数 - 最低点距今天数) / 周期天数 * 100
            rolling_high = high.rolling(period + 1)
            rolling_low = low.rolling(period + 1)
            
            aroon_up = rolling_high.apply(lambda x: 100 * (period - (period - x.argmax())) / period, raw=True)
            aroon_down = rolling_low.apply(lambda x: 100 * (period - (period - x.argmin())) / period, raw=True)
            
            features['aroon_up'] = float(aroon_up.iloc[-1]) if len(aroon_up) > 0 else 50.0
            features['aroon_down'] = float(aroon_down.iloc[-1]) if len(aroon_down) > 0 else 50.0
            features['aroon_oscillator'] = features['aroon_up'] - features['aroon_down']
        else:
            features['aroon_up'] = 50.0
            features['aroon_down'] = 50.0
            features['aroon_oscillator'] = 0.0
        
        # 4. Donchian Channel (布林带变体)
        if len(close) >= 20:
            upper = high.rolling(20).max()
            lower = low.rolling(20).min()
            middle = (upper + lower) / 2
            
            features['donchian_upper'] = float(upper.iloc[-1])
            features['donchian_lower'] = float(lower.iloc[-1])
            features['donchian_middle'] = float(middle.iloc[-1])
            features['donchian_position'] = (close.iloc[-1] - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1]) if upper.iloc[-1] != lower.iloc[-1] else 0.5
        else:
            features['donchian_upper'] = float(close.iloc[-1])
            features['donchian_lower'] = float(close.iloc[-1])
            features['donchian_middle'] = float(close.iloc[-1])
            features['donchian_position'] = 0.5
        
        # 5. Keltner Channel
        if len(close) >= 20:
            ema = close.ewm(span=20, adjust=False).mean()
            atr = (high - low).rolling(20).mean() * 2
            
            features['keltner_upper'] = float((ema + atr).iloc[-1])
            features['keltner_lower'] = float((ema - atr).iloc[-1])
            features['keltner_position'] = (close.iloc[-1] - (ema - atr).iloc[-1]) / (2 * atr.iloc[-1]) if atr.iloc[-1] != 0 else 0.5
        else:
            features['keltner_upper'] = float(close.iloc[-1])
            features['keltner_lower'] = float(close.iloc[-1])
            features['keltner_position'] = 0.5
        
        # 6. 成交量加权平均价 (VWAP) 偏离度
        if len(close) >= 20:
            typical_price = (high + low + close) / 3
            vwap = (typical_price * volume).rolling(20).sum() / volume.rolling(20).sum()
            features['vwap_deviation'] = (close.iloc[-1] - vwap.iloc[-1]) / vwap.iloc[-1] if vwap.iloc[-1] != 0 else 0.0
        else:
            features['vwap_deviation'] = 0.0
        
        # 7. 价格动量加速度
        if len(close) >= 10:
            momentum = close.pct_change(periods=5)
            momentum_acceleration = momentum.diff()
            features['momentum_acceleration'] = float(momentum_acceleration.iloc[-1]) if len(momentum_acceleration) > 0 else 0.0
        else:
            features['momentum_acceleration'] = 0.0
        
        # 8. 波动率压缩/扩张
        if len(close) >= 60:
            recent_vol = close.pct_change().iloc[-10:].std()
            long_vol = close.pct_change().iloc[-60:].std()
            features['volatility_squeeze'] = recent_vol / long_vol if long_vol != 0 else 1.0
            features['volatility_expansion'] = 1 if recent_vol > long_vol * 1.2 else 0
        else:
            features['volatility_squeeze'] = 1.0
            features['volatility_expansion'] = 0
        
        return features
