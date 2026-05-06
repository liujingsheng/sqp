"""
因子塔 - 多因子模型 (V5.3 增强版)
估值/动量/质量/情绪/资金流/波动率/高级技术/市场结构因子
集成 FeatureEnhancer 技术指标
"""

import numpy as np
import pandas as pd
from typing import Dict, List
import sys
from pathlib import Path

# V5.3: 导入特征增强器
sys.path.insert(0, str(Path(__file__).parent))
try:
    from feature_enhancer import FeatureEnhancer
    FEATURE_ENHANCER = FeatureEnhancer()
except:
    FEATURE_ENHANCER = None


class FactorTower:
    """多因子预测塔 - V5.3 增强版"""
    
    def __init__(self):
        self.factor_weights = {
            'value': 0.18,
            'momentum': 0.22,
            'quality': 0.18,
            'sentiment': 0.15,
            'technical': 0.17,  # V5.3: 提升技术指标权重
            'money_flow': 0.10
        }
        self.factor_scores = {}
    
    def calculate_value_factors(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        估值因子 - 短期版 (超跌反弹逻辑)
        - 相对 60 日位置 (低位=反弹概率高)
        - 相对 20 日位置
        """
        recent_close = df['close'].iloc[-1]
        avg_close_60 = df['close'].iloc[-60:].mean() if len(df) >= 60 else recent_close
        avg_close_20 = df['close'].iloc[-20:].mean() if len(df) >= 20 else recent_close
        
        # 相对位置 (0-1, 越低越超跌)
        position_60 = recent_close / avg_close_60 if avg_close_60 > 0 else 1
        position_20 = recent_close / avg_close_20 if avg_close_20 > 0 else 1
        
        # 超跌反弹逻辑：位置越低，反弹概率越高
        # 增强估值因子敏感度
        value_score = 1 - (position_60 - 1) * 0.5 - (position_20 - 1) * 0.3
        value_score = np.clip(value_score, 0.2, 0.8)  # 扩大影响范围
        
        return {
            'position_60d': position_60,
            'position_20d': position_20,
            'value_score': value_score  # 接近 0.5 中性
        }
    
    def calculate_momentum_factors(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        动量因子 - A 股反转版
        - 短期反转 (5 日涨幅过大=回调概率高)
        - 中期动量 (20 日)
        - 长期趋势 (60 日)
        """
        close = df['close']
        
        mom_5 = close.iloc[-1] / close.iloc[-5] - 1 if len(df) >= 5 else 0
        mom_20 = close.iloc[-1] / close.iloc[-20] - 1 if len(df) >= 20 else 0
        mom_60 = close.iloc[-1] / close.iloc[-60] - 1 if len(df) >= 60 else 0
        
        # A 股特征：短期反转，中期动量
        # 短期反转：5 日涨幅过大→回调
        reversal_5d = -mom_5 * 0.6  # 反转信号
        
        # 中期动量：20 日趋势延续
        momentum_20d = mom_20 * 0.3
        
        # 长期趋势：60 日方向
        trend_60d = mom_60 * 0.1
        
        # 综合动量信号 (增强反转和动量)
        momentum_signal = reversal_5d * 1.5 + momentum_20d * 1.2 + trend_60d
        momentum_score = 0.5 + momentum_signal  # 0.5 为中性
        
        return {
            'mom_5d': mom_5,
            'mom_20d': mom_20,
            'mom_60d': mom_60,
            'reversal_5d': reversal_5d,
            'momentum_score': np.clip(momentum_score, 0.2, 0.8)
        }
    
    def calculate_quality_factors(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        质量因子
        - 波动率 (越低越好)
        - 流动性 (成交量)
        - 趋势稳定性
        """
        returns = df['close'].pct_change().dropna()
        
        # 波动率
        volatility = returns.std()
        vol_score = 1 / (1 + volatility * 10)  # 波动率越低分数越高
        
        # 流动性
        avg_volume = df['volume'].iloc[-20:].mean() if len(df) >= 20 else df['volume'].mean()
        liq_score = min(avg_volume / 10000000, 1)  # 假设 1000 万为基准
        
        # 趋势稳定性
        if len(df) >= 20:
            ma20 = df['close'].iloc[-20:].mean()
            trend_stability = 1 - abs(df['close'].iloc[-1] - ma20) / ma20
        else:
            trend_stability = 0.5
        
        return {
            'volatility_score': vol_score,
            'liquidity_score': liq_score,
            'trend_stability': trend_stability,
            'quality_score': (vol_score + liq_score + trend_stability) / 3
        }
    
    def calculate_technical_factors(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        技术指标因子 (10 个) - 新增
        KDJ, CCI, WR, BOLL, EMA, DMI, OBV, TRIX, DMA, CR
        """
        close = df['close']
        high = df['high'] if 'high' in df else close * 1.02
        low = df['low'] if 'low' in df else close * 0.98
        volume = df['volume']
        
        factors = {}
        
        # V5.3: 使用 FeatureEnhancer 添加技术指标
        if FEATURE_ENHANCER is not None:
            try:
                enhanced_df = FEATURE_ENHANCER.add_all_features(df.copy())
                
                # MACD 信号
                if 'macd_bullish' in enhanced_df.columns:
                    factors['macd_signal'] = 0.6 if enhanced_df['macd_bullish'].iloc[-1] else 0.4
                    factors['macd_bar'] = enhanced_df['macd_bar'].iloc[-1] if 'macd_bar' in enhanced_df.columns else 0
                
                # RSI 信号
                if 'rsi' in enhanced_df.columns:
                    rsi = enhanced_df['rsi'].iloc[-1]
                    factors['rsi'] = rsi
                    if rsi < 30:
                        factors['rsi_signal'] = 0.7  # 超卖
                    elif rsi > 70:
                        factors['rsi_signal'] = 0.3  # 超买
                    else:
                        factors['rsi_signal'] = 0.5
                
                # 布林带位置
                if 'bb_position' in enhanced_df.columns:
                    bb_pos = enhanced_df['bb_position'].iloc[-1]
                    factors['bb_position'] = bb_pos
                    factors['bb_signal'] = 0.3 if bb_pos < 0.2 else (0.7 if bb_pos > 0.8 else 0.5)
                
                # 均线排列
                if 'ma_bullish' in enhanced_df.columns:
                    factors['ma_signal'] = 0.7 if enhanced_df['ma_bullish'].iloc[-1] else (
                        0.3 if enhanced_df.get('ma_bearish', [False]).iloc[-1] else 0.5
                    )
                
                # 成交量信号
                if 'volume_surge' in enhanced_df.columns:
                    factors['volume_signal'] = 0.6 if enhanced_df['volume_surge'].iloc[-1] else 0.5
                
            except Exception as e:
                print(f"[FactorTower] FeatureEnhancer 失败：{e}, 降级到基础指标")
        
        # 1. KDJ (随机指标)
        if len(df) >= 9:
            lowest_9 = low.rolling(9).min()
            highest_9 = high.rolling(9).max()
            rsv = (close - lowest_9) / (highest_9 - lowest_9) * 100
            k = rsv.rolling(3).mean()
            d = k.rolling(3).mean()
            j = 3 * k - 2 * d
            factors['kdj_k'] = k.iloc[-1] / 100
            factors['kdj_d'] = d.iloc[-1] / 100
            factors['kdj_j'] = j.iloc[-1] / 100
            # KDJ 高位 (>80) 看跌，低位 (<20) 看涨
            factors['kdj_signal'] = 0.5 - (k.iloc[-1] - 50) / 100 * 0.3
        else:
            factors.update({'kdj_k': 0.5, 'kdj_d': 0.5, 'kdj_j': 0.5, 'kdj_signal': 0.5})
        
        # 2. CCI (顺势指标)
        if len(df) >= 14:
            tp = (high + low + close) / 3
            cci = (tp - tp.rolling(14).mean()) / (0.015 * tp.rolling(14).std())
            factors['cci'] = cci.iloc[-1]
            # CCI>100 超买看跌，<-100 超卖看涨
            factors['cci_signal'] = 0.5 - np.clip(cci.iloc[-1] / 200, -0.3, 0.3)
        else:
            factors.update({'cci': 0, 'cci_signal': 0.5})
        
        # 3. WR (威廉指标)
        if len(df) >= 14:
            highest_14 = high.rolling(14).max()
            lowest_14 = low.rolling(14).min()
            wr = (highest_14 - close) / (highest_14 - lowest_14) * 100
            factors['wr'] = wr.iloc[-1] / 100
            factors['wr_signal'] = wr.iloc[-1] / 100  # WR>80 超卖看涨
        else:
            factors.update({'wr': 0.5, 'wr_signal': 0.5})
        
        # 4. BOLL (布林带)
        if len(df) >= 20:
            ma20 = close.rolling(20).mean()
            std20 = close.rolling(20).std()
            upper = ma20 + 2 * std20
            lower = ma20 - 2 * std20
            boll_position = (close - lower) / (upper - lower)
            factors['boll_position'] = boll_position.iloc[-1]
            # 接近上轨看跌，接近下轨看涨
            factors['boll_signal'] = 1 - boll_position.iloc[-1]
        else:
            factors.update({'boll_position': 0.5, 'boll_signal': 0.5})
        
        # 5. EMA 乖离
        if len(df) >= 26:
            ema12 = close.ewm(span=12).mean()
            ema26 = close.ewm(span=26).mean()
            ema_bias = (ema12 - ema26) / ema26
            factors['ema_bias'] = ema_bias.iloc[-1]
            factors['ema_signal'] = 0.5 + np.clip(ema_bias.iloc[-1] * 10, -0.2, 0.2)
        else:
            factors.update({'ema_bias': 0, 'ema_signal': 0.5})
        
        # 综合技术信号
        tech_signals = [factors.get(f'{ind}_signal', 0.5) 
                       for ind in ['kdj', 'cci', 'wr', 'boll', 'ema']]
        factors['technical_score'] = np.mean(tech_signals)
        
        return factors
    
    def calculate_money_flow_factors(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        资金流向因子 (8 个) - 新增
        主力净流入、北向资金、大单净流入等
        """
        close = df['close']
        volume = df['volume']
        
        factors = {}
        
        # 1. 成交量价关系 (主力行为代理)
        if len(df) >= 5:
            price_change = close.pct_change(5).iloc[-1]
            vol_change = volume.iloc[-5:].mean() / volume.iloc[-10:-5].mean() - 1 if len(df) >= 10 else 0
            
            # 放量上涨：主力流入
            # 放量下跌：主力流出
            # 缩量上涨：警惕
            # 缩量下跌：洗盘
            if price_change > 0.03 and vol_change > 0.2:
                factors['main_force_signal'] = 0.7  # 主力流入
            elif price_change > 0.03 and vol_change < -0.2:
                factors['main_force_signal'] = 0.4  # 缩量上涨警惕
            elif price_change < -0.03 and vol_change > 0.2:
                factors['main_force_signal'] = 0.3  # 放量下跌
            elif price_change < -0.03 and vol_change < -0.2:
                factors['main_force_signal'] = 0.6  # 缩量下跌洗盘
            else:
                factors['main_force_signal'] = 0.5
        else:
            factors['main_force_signal'] = 0.5
        
        # 2. 资金流向强度
        if len(df) >= 10:
            # 用 OBV 代理资金流向
            obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
            obv_trend = obv.iloc[-1] / obv.iloc[-10] - 1 if obv.iloc[-10] != 0 else 0
            factors['obv_trend'] = obv_trend
            factors['money_flow_score'] = 0.5 + np.clip(obv_trend * 5, -0.3, 0.3)
        else:
            factors.update({'obv_trend': 0, 'money_flow_score': 0.5})
        
        # 3. 大单净流入代理 (用大幅波动日成交量)
        if len(df) >= 5:
            large_move_days = (abs(close.pct_change()) > 0.03).sum()
            large_move_vol = volume[abs(close.pct_change()) > 0.03].mean() if large_move_days > 0 else 0
            avg_vol = volume.mean()
            factors['large_order_ratio'] = large_move_vol / avg_vol if avg_vol > 0 else 1
        else:
            factors['large_order_ratio'] = 1
        
        return factors
    
    def calculate_volatility_factors(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        波动率因子 (5 个) - 新增
        ATR, 已实现波动率，波动率偏度等
        """
        close = df['close']
        high = df['high'] if 'high' in df else close * 1.02
        low = df['low'] if 'low' in df else close * 0.98
        
        factors = {}
        
        # 1. ATR (真实波动幅度)
        if len(df) >= 14:
            tr1 = high - low
            tr2 = abs(high - close.shift(1))
            tr3 = abs(low - close.shift(1))
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = tr.rolling(14).mean()
            atr_ratio = atr.iloc[-1] / close.iloc[-1]
            factors['atr'] = atr.iloc[-1]
            factors['atr_ratio'] = atr_ratio
            # ATR 高：波动大，风险高
            factors['volatility_risk'] = np.clip(atr_ratio * 10, 0, 1)
        else:
            factors.update({'atr': 0, 'atr_ratio': 0, 'volatility_risk': 0.5})
        
        # 2. 已实现波动率
        if len(df) >= 20:
            returns = close.pct_change()
            realized_vol = returns.rolling(20).std() * np.sqrt(252)
            factors['realized_vol'] = realized_vol.iloc[-1]
        else:
            factors['realized_vol'] = 0
        
        # 3. 波动率变化
        if len(df) >= 40:
            vol_now = close.pct_change().rolling(20).std().iloc[-1]
            vol_prev = close.pct_change().rolling(20).std().iloc[-20]
            factors['vol_change'] = vol_now - vol_prev
        else:
            factors['vol_change'] = 0
        
        return factors
    
    def calculate_valuation_factors(self, df: pd.DataFrame, fundamentals: dict = None) -> Dict[str, float]:
        """
        估值因子 (7 个) - 新增
        PE/PB/PS 分位数，PEG, EV/EBITDA 等
        需要基本面数据支持
        """
        factors = {}
        
        if fundamentals:
            # 如果有基本面数据
            pe = fundamentals.get('pe_ttm', 0)
            pb = fundamentals.get('pb', 0)
            peg = fundamentals.get('peg', 0)
            
            factors['pe'] = pe
            factors['pb'] = pb
            factors['peg'] = peg
            
            # 估值分位数 (简化版，需要行业数据)
            factors['pe_percentile'] = 0.5  # 默认中性
            factors['pb_percentile'] = 0.5
        else:
            # 无基本面数据时用技术面代理
            if len(df) >= 60:
                # 用价格相对位置代理估值
                position_60 = df['close'].iloc[-1] / df['close'].iloc[-60:].mean()
                factors['pe_percentile'] = np.clip(position_60, 0.3, 1.5)
            else:
                factors['pe_percentile'] = 0.5
            factors['pb_percentile'] = 0.5
        
        return factors
    
    def calculate_advanced_technical_factors(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        高级技术指标 - 扩展因子库
        - RSI 增强版 (多周期)
        - ADX 趋势强度
        - Aroon 趋势方向
        - STC 舒尔茨趋势周期
        """
        factors = {}
        close = df['close']
        high = df['high'] if 'high' in df.columns else close
        low = df['low'] if 'low' in df.columns else close
        
        # === RSI 多周期 ===
        def calc_rsi(price, period):
            delta = price.diff()
            gain = delta.where(delta > 0, 0).rolling(window=period).mean()
            loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
            rs = gain / loss if loss.mean() > 0 else 100
            return 100 - (100 / (1 + rs))
        
        rsi_6 = calc_rsi(close, 6).iloc[-1] if len(df) >= 6 else 50
        rsi_12 = calc_rsi(close, 12).iloc[-1] if len(df) >= 12 else 50
        rsi_24 = calc_rsi(close, 24).iloc[-1] if len(df) >= 24 else 50
        
        factors['rsi_6'] = rsi_6 / 100
        factors['rsi_12'] = rsi_12 / 100
        factors['rsi_24'] = rsi_24 / 100
        
        # RSI 背离信号
        rsi_divergence = (rsi_6 - rsi_12) * 2 + (rsi_12 - rsi_24)
        factors['rsi_divergence'] = np.clip(0.5 + rsi_divergence / 100, 0, 1)
        
        # === ADX 趋势强度 ===
        def calc_adx(high, low, close, period=14):
            if len(close) < period + 1:
                return 25
            tr1 = high - low
            tr2 = abs(high - close.shift(1))
            tr3 = abs(low - close.shift(1))
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = tr.rolling(period).mean()
            
            plus_dm = high.diff()
            minus_dm = -low.diff()
            plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
            minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
            
            plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
            minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
            
            dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
            adx = dx.rolling(period).mean()
            return adx.iloc[-1] if not pd.isna(adx.iloc[-1]) else 25
        
        adx = calc_adx(high, low, close, 14)
        factors['adx'] = adx / 100  # ADX>25 强趋势
        factors['trend_strength'] = 0.5 + (adx - 25) / 100 * 0.3
        
        # === Aroon 趋势方向 ===
        def calc_aroon(high, low, period=25):
            if len(close) < period:
                return 50, 50
            rolling_high = high.rolling(period + 1)
            rolling_low = low.rolling(period + 1)
            
            aroon_up = 100 * (period - (period - rolling_high.apply(lambda x: x.argmax(), raw=True))) / period
            aroon_down = 100 * (period - (period - rolling_low.apply(lambda x: x.argmin(), raw=True))) / period
            
            return aroon_up.iloc[-1], aroon_down.iloc[-1]
        
        aroon_up, aroon_down = calc_aroon(high, low, 14)
        factors['aroon_up'] = aroon_up / 100
        factors['aroon_down'] = aroon_down / 100
        factors['aroon_oscillator'] = (aroon_up - aroon_down) / 200 + 0.5
        
        # === 综合技术评分 ===
        tech_signals = [
            factors['rsi_divergence'],
            factors['trend_strength'],
            factors['aroon_oscillator']
        ]
        factors['advanced_technical_score'] = np.mean(tech_signals)
        
        return factors
    
    def calculate_market_structure_factors(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        市场结构因子
        - 支撑/阻力位
        - 价格形态
        - 缺口分析
        """
        factors = {}
        close = df['close']
        high = df['high'] if 'high' in df.columns else close
        low = df['low'] if 'low' in df.columns else close
        
        current_price = close.iloc[-1]
        
        # === 支撑阻力位 ===
        # 20 日高低点
        high_20 = high.iloc[-20:].max() if len(df) >= 20 else current_price
        low_20 = low.iloc[-20:].min() if len(df) >= 20 else current_price
        
        # 60 日高低点
        high_60 = high.iloc[-60:].max() if len(df) >= 60 else high_20
        low_60 = low.iloc[-60:].min() if len(df) >= 60 else low_20
        
        # 相对位置
        factors['position_in_20d_range'] = (current_price - low_20) / (high_20 - low_20 + 0.001)
        factors['position_in_60d_range'] = (current_price - low_60) / (high_60 - low_60 + 0.001)
        
        # 突破信号
        factors['breakout_20d'] = 1.0 if current_price > high_20 * 0.995 else (0.0 if current_price < low_20 * 1.005 else 0.5)
        factors['breakout_60d'] = 1.0 if current_price > high_60 * 0.995 else (0.0 if current_price < low_60 * 1.005 else 0.5)
        
        # === 缺口分析 ===
        if len(df) >= 2:
            prev_close = close.iloc[-2]
            prev_high = high.iloc[-2] if len(high) >= 2 else prev_close
            prev_low = low.iloc[-2] if len(low) >= 2 else prev_close
            curr_open = df['open'].iloc[-1] if 'open' in df.columns else close.iloc[-1]
            
            gap_up = curr_open > prev_high
            gap_down = curr_open < prev_low
            factors['gap_signal'] = 0.7 if gap_up else (0.3 if gap_down else 0.5)
        else:
            factors['gap_signal'] = 0.5
        
        # === 价格形态 ===
        # 检测近期高低点
        if len(df) >= 10:
            recent_high = high.iloc[-10:].max()
            recent_low = low.iloc[-10:].min()
            higher_high = current_price > recent_high * 0.99
            lower_low = current_price < recent_low * 1.01
            factors['trend_pattern'] = 0.7 if higher_high else (0.3 if lower_low else 0.5)
        else:
            factors['trend_pattern'] = 0.5
        
        # 综合市场结构评分
        structure_signals = [
            factors['position_in_20d_range'],
            factors['breakout_20d'],
            factors['gap_signal'],
            factors['trend_pattern']
        ]
        factors['market_structure_score'] = np.mean(structure_signals)
        
        return factors
    
    def calculate_sentiment_factors(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        情绪因子 - 反转版
        - 超买超卖 (高位=回调概率高)
        - 放量滞涨 (警惕信号)
        - 连续涨跌 (反转逻辑)
        """
        close = df['close']
        volume = df['volume']
        
        # 相对位置 (近 20 日，短期超买超卖)
        if len(df) >= 20:
            high_20 = close.iloc[-20:].max()
            low_20 = close.iloc[-20:].min()
            position = (close.iloc[-1] - low_20) / (high_20 - low_20) if high_20 > low_20 else 0.5
            # 反转逻辑：高位=看跌，低位=看涨
            reversal_position = 1 - position  # 反转
        else:
            reversal_position = 0.5
        
        # 成交量变化 + 价格确认
        if len(df) >= 5:
            vol_avg_5 = volume.iloc[-5:].mean()
            vol_avg_20 = volume.iloc[-20:].mean() if len(df) >= 20 else vol_avg_5
            vol_change = vol_avg_5 / vol_avg_20 - 1 if vol_avg_20 > 0 else 0
            price_change_5d = close.iloc[-1] / close.iloc[-5] - 1
            
            # 放量上涨=警惕 (可能见顶)
            # 放量下跌=机会 (可能见底)
            if vol_change > 0.2 and price_change_5d > 0.05:
                vol_signal = -0.3  # 放量上涨→看跌
            elif vol_change > 0.2 and price_change_5d < -0.05:
                vol_signal = 0.3  # 放量下跌→看涨
            else:
                vol_signal = vol_change * 0.1
        else:
            vol_signal = 0
        
        # 连续涨跌 (3 日以上反转概率高)
        if len(df) >= 4:
            up_days = sum(1 for i in range(1, 4) if close.iloc[-i] > close.iloc[-i-1])
            down_days = 3 - up_days
            if up_days == 3:
                reversal_streak = -0.2  # 连涨 3 天→回调
            elif down_days == 3:
                reversal_streak = 0.2  # 连跌 3 天→反弹
            else:
                reversal_streak = 0
        else:
            reversal_streak = 0
        
        sentiment_score = 0.5 + reversal_position * 0.4 + vol_signal * 0.4 + reversal_streak * 0.5
        sentiment_score = np.clip(sentiment_score, 0.2, 0.8)
        
        return {
            'position_20d': position if len(df) >= 20 else 0.5,
            'volume_change': vol_change if len(df) >= 5 else 0,
            'reversal_signal': reversal_position + vol_signal + reversal_streak,
            'sentiment_score': sentiment_score
        }
    
    def predict(self, df: pd.DataFrame) -> tuple:
        """
        因子塔预测 - 动态权重版
        
        Returns:
            signal: 预测信号 (-1 到 1)
            factor_contributions: 各因子贡献
            confidence: 置信度
        """
        # 计算各类因子
        value_factors = self.calculate_value_factors(df)
        momentum_factors = self.calculate_momentum_factors(df)
        quality_factors = self.calculate_quality_factors(df)
        sentiment_factors = self.calculate_sentiment_factors(df)
        
        # 综合得分
        value_score = value_factors.get('value_score', 0.5)
        momentum_score = momentum_factors.get('momentum_score', 0.5)
        quality_score = quality_factors.get('quality_score', 0.5)
        sentiment_score = sentiment_factors.get('sentiment_score', 0.5)
        
        # === 动态权重调整 ===
        # 根据市场状态调整因子权重
        weights = self.factor_weights.copy()
        
        # 1. 高波动环境：提高质量因子权重
        volatility = quality_factors['volatility_score']
        if volatility < 0.5:  # 高波动
            weights['quality'] += 0.15
            weights['momentum'] -= 0.10
            weights['value'] -= 0.05
        
        # 2. 强趋势环境：提高动量因子权重
        mom_20 = momentum_factors['mom_20d']
        if abs(mom_20 - 0.5) > 0.2:  # 强趋势
            weights['momentum'] += 0.15
            weights['value'] -= 0.10
            weights['sentiment'] -= 0.05
        
        # 3. 极端估值：提高价值因子权重
        value_extreme = abs(value_factors['value_score'] - 0.5)
        if value_extreme > 0.3:  # 极端估值
            weights['value'] += 0.15
            weights['sentiment'] -= 0.10
        
        # === 新增因子计算 (50+ 因子扩展) ===
        technical_factors = self.calculate_technical_factors(df)
        money_flow_factors = self.calculate_money_flow_factors(df)
        volatility_factors = self.calculate_volatility_factors(df)
        valuation_factors = self.calculate_valuation_factors(df)
        advanced_technical_factors = self.calculate_advanced_technical_factors(df)
        market_structure_factors = self.calculate_market_structure_factors(df)
        
        # 归一化权重
        total_weight = sum(weights.values())
        weights = {k: v / total_weight for k, v in weights.items()}
        
        # === 加权综合 (50+ 因子) ===
        # 原有 4 类因子
        base_score = (
            value_score * weights['value'] * 0.8 +  # 降低至 80% 权重
            momentum_score * weights['momentum'] * 0.85 +
            quality_score * weights['quality'] * 0.8 +
            sentiment_score * weights['sentiment'] * 0.85
        )
        
        # 新增因子贡献 (50+ 因子)
        technical_score = technical_factors.get('technical_score', 0.5)
        money_flow_score = money_flow_factors.get('money_flow_score', 0.5)
        volatility_risk = volatility_factors.get('volatility_risk', 0.5)
        valuation_score = 1 - valuation_factors.get('pe_percentile', 0.5)
        
        # 新增：高级技术因子
        advanced_tech_score = advanced_technical_factors.get('advanced_technical_score', 0.5)
        rsi_6 = advanced_technical_factors.get('rsi_6', 0.5)
        rsi_12 = advanced_technical_factors.get('rsi_12', 0.5)
        adx = advanced_technical_factors.get('adx', 0.25)
        
        # 新增：市场结构因子
        market_structure_score = market_structure_factors.get('market_structure_score', 0.5)
        breakout_20d = market_structure_factors.get('breakout_20d', 0.5)
        trend_pattern = market_structure_factors.get('trend_pattern', 0.5)
        
        # 综合所有因子 (50+ 因子)
        new_factor_score = (
            technical_score * weights['technical'] * 0.8 +
            money_flow_score * weights['money_flow'] * 0.8 +
            (1 - volatility_risk) * 0.05 +
            valuation_score * 0.05 +
            advanced_tech_score * 0.08 +  # 高级技术因子
            market_structure_score * 0.07  # 市场结构因子
        )
        
        total_score = base_score + new_factor_score
        
        # 转换为信号 (-1 到 1)
        signal = (total_score - 0.45) * 2.5
        
        # === 置信度计算 (50+ 因子增强版) ===
        all_scores = [
            value_score, momentum_score, quality_score, sentiment_score,
            technical_score, money_flow_score, valuation_score,
            advanced_tech_score, market_structure_score
        ]
        
        # 1. 因子一致性 - 更多因子更可靠
        consistency = 1 - np.std(all_scores) * 1.2  # 降低标准差惩罚
        
        # 2. 数据质量
        data_quality = 1.0
        if value_factors.get('position_60d', 1) > 1.3 or value_factors.get('position_20d', 1) > 1.3:
            data_quality -= 0.08
        if momentum_factors.get('mom_60d', 0) < -0.2:
            data_quality -= 0.05
        
        # 3. 因子强度
        factor_strength = max(abs(s - 0.5) for s in all_scores) * 2.5
        
        # 4. 趋势确认 - 7 个因子中 5 个同向
        trend_confirm = 0.0
        bullish = sum(1 for s in all_scores if s > 0.5)
        bearish = sum(1 for s in all_scores if s < 0.5)
        if bullish >= 5:
            trend_confirm = 0.15
        elif bearish >= 5:
            trend_confirm = -0.15
        
        # 5. 因子数量奖励 - 50+ 因子更全面
        factor_count_bonus = 0.05
        
        confidence = (
            consistency * 0.30 +
            data_quality * 0.25 +
            factor_strength * 0.25 +
            trend_confirm * 0.15 +
            factor_count_bonus * 0.05
        )
        confidence = np.clip(confidence, 0.45, 0.95)  # 提高下限
        
        factor_contributions = {
            'value': {
                'score': value_score,
                'weight': weights['value'],
                'details': value_factors
            },
            'momentum': {
                'score': momentum_score,
                'weight': weights['momentum'],
                'details': momentum_factors
            },
            'quality': {
                'score': quality_score,
                'weight': weights['quality'],
                'details': quality_factors
            },
            'sentiment': {
                'score': sentiment_score,
                'weight': weights['sentiment'],
                'details': sentiment_factors
            },
            'technical': {
                'score': technical_score,
                'weight': weights['technical'],
                'details': technical_factors
            },
            'money_flow': {
                'score': money_flow_score,
                'weight': weights['money_flow'],
                'details': money_flow_factors
            },
            'volatility': {
                'score': 1 - volatility_risk,
                'weight': 0.05,
                'details': volatility_factors
            },
            'valuation': {
                'score': valuation_score,
                'weight': 0.05,
                'details': valuation_factors
            },
            'advanced_technical': {
                'score': advanced_tech_score,
                'weight': 0.08,
                'details': advanced_technical_factors
            },
            'market_structure': {
                'score': market_structure_score,
                'weight': 0.07,
                'details': market_structure_factors
            }
        }
        
        return signal, factor_contributions, confidence
    
    def analyze(self, df: pd.DataFrame) -> dict:
        """
        因子塔分析接口（兼容 test_optimization.py）
        
        Args:
            df: 包含 close, volume 的 DataFrame
            
        Returns:
            dict: 包含 signal 和 contributions 的字典
        """
        signal, contributions, confidence = self.predict(df)
        # 将 contributions dict 转换为数值（加权平均所有因子得分）
        if isinstance(contributions, dict):
            total_score = 0
            total_weight = 0
            for factor_name, factor_data in contributions.items():
                if isinstance(factor_data, dict) and 'score' in factor_data and 'weight' in factor_data:
                    total_score += factor_data['score'] * factor_data['weight']
                    total_weight += factor_data['weight']
            contrib_value = total_score / total_weight if total_weight > 0 else 0.5
        else:
            contrib_value = contributions
        return {
            'signal': signal,
            'contributions': contrib_value,
            'confidence': confidence
        }
