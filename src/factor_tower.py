"""
因子塔 - 多因子模型 (V5.4 ML增强版)
估值/动量/质量/情绪/资金流/波动率/高级技术/市场结构因子
集成 FeatureEnhancer 技术指标 + ML模型预测
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import pickle
import sys
import os
from pathlib import Path

# V5.3: 导入特征增强器
sys.path.insert(0, str(Path(__file__).parent))
try:
    from feature_enhancer import FeatureEnhancer
    FEATURE_ENHANCER = FeatureEnhancer()
except:
    FEATURE_ENHANCER = None

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / 'models'


class FactorTower:
    """多因子预测塔 - V5.4 ML增强版"""
    
    def __init__(self, code: str = None):
        """
        Args:
            code: 股票代码 (如 sh.600519 / 600519 / sz.002415 / 002415)，
                  用于自动加载对应的因子 ML 模型
        """
        self.code = code
        self.factor_weights = {
            'value': 0.25,  # 提高估值因子权重
            'momentum': 0.35,  # 提高动量因子权重（主要信号）
            'quality': 0.05,  # 大幅降低质量因子权重（总是0.9+）
            'sentiment': 0.10,  # 继续调低（原0.15）
            'technical': 0.12,  # 技术指标
            'money_flow': 0.08  # 资金流
        }
        self.factor_scores = {}
        
        # ML模型相关
        self.model = None
        self.model_metadata = None
        self.model_type = None
        self.feature_names = None
        self.feature_means = None
        self.feature_stds = None
        
        # 如果指定了代码，自动加载模型
        if code:
            self.load_model(code)
    
    # ═══════════════════════════════════════════════════════════
    #  ML 模型支持 (V5.4 新增)
    # ═══════════════════════════════════════════════════════════
    
    def _sanitize_code(self, code: str) -> str:
        """将代码标准化为纯数字格式"""
        # 处理 sh.600519 / SH600519 / 600519.SH 等各种格式
        code = code.strip()
        # 带点格式: sh.600519, sz.301308
        for prefix in ['sh.', 'sz.', 'SH.', 'SZ.', 'hk.', 'HK.']:
            if code.lower().startswith(prefix):
                return code[len(prefix):]
        # 无点格式: SH600519, SZ301308
        for prefix in ['SH', 'SZ', 'sh', 'sz', 'HK', 'hk']:
            if code.startswith(prefix) and code[len(prefix):].isdigit():
                return code[len(prefix):]
        return code
    
    def load_model(self, code: str) -> bool:
        """
        加载股票对应的因子 ML 模型
        
        Args:
            code: 股票代码 (各种格式均可，如 sh.600519 / 600519 / 600519.SH)
        
        Returns:
            bool: 是否加载成功
        """
        self.code = code
        clean_code = self._sanitize_code(code)
        
        # 尝试多种路径格式
        candidate_paths = [
            MODELS_DIR / f"{clean_code}_factor.pkl",
            MODELS_DIR / f"{code}_factor.pkl",
            MODELS_DIR / f"{code.lower()}_factor.pkl",
        ]
        
        for model_path in candidate_paths:
            if model_path.exists():
                try:
                    with open(model_path, 'rb') as f:
                        data = pickle.load(f)
                    
                    self.model = data.get('model')
                    self.model_metadata = data
                    self.model_type = data.get('model_type', 'unknown')
                    self.feature_names = data.get('feature_names', [])
                    self.feature_means = data.get('feature_means', None)
                    self.feature_stds = data.get('feature_stds', None)
                    
                    metrics = data.get('metrics', {})
                    val_dir_acc = metrics.get('val_dir_acc', 0)
                    val_acc = metrics.get('val_acc', metrics.get('val_r2', 0))
                    
                    # V2修复: 检测是否为分类模型
                    is_classifier = hasattr(self.model, 'predict_proba')
                    model_desc = f"type={self.model_type}, dir_acc={val_dir_acc:.2%}"
                    if is_classifier:
                        model_desc += f", acc={val_acc:.4f}"
                    else:
                        model_desc += f", r2={val_acc:.3f}"
                    
                    print(f"[FactorTower] ✅ 加载 ML 模型: {model_path.name} "
                          f"({model_desc})")
                    return True
                    
                except Exception as e:
                    print(f"[FactorTower] ⚠️ 加载模型失败 {model_path}: {e}")
                    continue
        
        print(f"[FactorTower] ⚠️ 未找到 ML 模型 for {clean_code}，将使用规则引擎")
        return False
    
    def _compute_ml_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        计算与训练脚本一致的 ML 因子特征
        
        Args:
            df: 包含 open, high, low, close, volume, amount(可选), turn(可选) 的 DataFrame
        
        Returns:
            np.ndarray: 特征向量 (1, n_features)
        """
        close = df['close']
        high = df['high'] if 'high' in df.columns else close
        low = df['low'] if 'low' in df.columns else close
        volume = df['volume']
        amount = df['amount'] if 'amount' in df.columns else volume * close
        
        features = {}
        
        # 1. 动量因子
        features['ret_5d'] = (close.iloc[-1] - close.iloc[-6]) / (close.iloc[-6] + 1e-10) if len(df) >= 6 else 0
        features['ret_10d'] = (close.iloc[-1] - close.iloc[-11]) / (close.iloc[-11] + 1e-10) if len(df) >= 11 else 0
        features['ret_20d'] = (close.iloc[-1] - close.iloc[-21]) / (close.iloc[-21] + 1e-10) if len(df) >= 21 else 0
        features['ret_60d'] = (close.iloc[-1] - close.iloc[-61]) / (close.iloc[-61] + 1e-10) if len(df) >= 61 else 0
        
        # 2. 波动率因子
        returns = close.pct_change().dropna()
        features['vol_5d'] = returns.iloc[-5:].std() if len(returns) >= 5 else 0
        features['vol_20d'] = returns.iloc[-20:].std() if len(returns) >= 20 else returns.std()
        features['vol_60d'] = returns.iloc[-60:].std() if len(returns) >= 60 else returns.std()
        
        # ATR ratio (简化版)
        tr_data = pd.DataFrame({
            'tr1': high - low,
            'tr2': abs(high - close.shift(1)),
            'tr3': abs(low - close.shift(1))
        }).max(axis=1)
        atr = tr_data.iloc[-14:].mean() if len(tr_data) >= 14 else tr_data.mean()
        features['atr_ratio'] = atr / (close.iloc[-1] + 1e-10)
        
        # 3. 成交量因子
        vol_5 = volume.iloc[-5:].mean() if len(df) >= 5 else volume.mean()
        vol_20 = volume.iloc[-20:].mean() if len(df) >= 20 else volume.mean()
        vol_60 = volume.iloc[-60:].mean() if len(df) >= 60 else volume.mean()
        features['vol_ratio_5_20'] = vol_5 / (vol_20 + 1e-10)
        features['vol_ratio_5_60'] = vol_5 / (vol_60 + 1e-10)
        features['volume_change_5d'] = (volume.iloc[-1] - volume.iloc[-6]) / (volume.iloc[-6] + 1e-10) if len(df) >= 6 else 0
        
        amount_5 = amount.iloc[-5:].mean() if len(df) >= 5 else amount.mean()
        features['amount_ma5'] = amount_5
        features['amount_ratio'] = amount.iloc[-1] / (amount_5 + 1e-10)
        
        # 4. 均线偏离因子
        ma5 = close.iloc[-5:].mean() if len(df) >= 5 else close.mean()
        ma10 = close.iloc[-10:].mean() if len(df) >= 10 else close.mean()
        ma20 = close.iloc[-20:].mean() if len(df) >= 20 else close.mean()
        ma60 = close.iloc[-60:].mean() if len(df) >= 60 else close.mean()
        
        cur = close.iloc[-1]
        features['ma5_dev'] = (cur - ma5) / (ma5 + 1e-10)
        features['ma10_dev'] = (cur - ma10) / (ma10 + 1e-10)
        features['ma20_dev'] = (cur - ma20) / (ma20 + 1e-10)
        features['ma60_dev'] = (cur - ma60) / (ma60 + 1e-10)
        features['ma_bull_alignment'] = ((ma5 > ma10) + (ma10 > ma20) + (ma20 > ma60)) / 3.0
        
        # 5. RSI 因子 (简化版)
        def _quick_rsi(data, period):
            if len(data) < period + 1:
                return 50.0
            delta = data.diff().dropna().iloc[-period:]
            gain = delta[delta > 0].sum() / period
            loss = abs(delta[delta < 0].sum()) / period
            if loss == 0:
                return 100.0
            rs = gain / (loss + 1e-10)
            return 100.0 - 100.0 / (1.0 + rs)
        
        features['rsi_6'] = _quick_rsi(close, 6) / 100.0
        features['rsi_12'] = _quick_rsi(close, 12) / 100.0
        features['rsi_14'] = _quick_rsi(close, 14) / 100.0
        features['rsi_24'] = _quick_rsi(close, 24) / 100.0
        
        # 6. 趋势强度因子
        if len(df) >= 20:
            h20 = high.iloc[-20:].max()
            l20 = low.iloc[-20:].min()
            features['high_low_ratio_20'] = (h20 - l20) / (cur + 1e-10)
            features['price_position_20'] = (cur - l20) / (h20 - l20 + 1e-10)
        else:
            features['high_low_ratio_20'] = 0.05
            features['price_position_20'] = 0.5
        
        # 7. MACD 相关
        ema12 = close.ewm(span=12, min_periods=12, adjust=False).mean()
        ema26 = close.ewm(span=26, min_periods=26, adjust=False).mean()
        features['macd_dif'] = ema12.iloc[-1] - ema26.iloc[-1]
        features['macd_dif_norm'] = features['macd_dif'] / (cur + 1e-10)
        
        # 8. 涨跌持续度
        up = (close.diff() > 0).astype(float)
        features['up_streak_5d'] = up.iloc[-5:].mean() if len(up) >= 5 else 0.5
        features['up_streak_10d'] = up.iloc[-10:].mean() if len(up) >= 10 else 0.5
        
        # 9. 换手率因子
        if 'turn' in df.columns:
            turn = df['turn']
            features['turn_5d'] = turn.iloc[-5:].mean() if len(turn) >= 5 else turn.mean()
            features['turn_20d'] = turn.iloc[-20:].mean() if len(turn) >= 20 else turn.mean()
            features['turn_ratio'] = features['turn_5d'] / (features['turn_20d'] + 1e-10)
        else:
            features['turn_5d'] = 0
            features['turn_20d'] = 0
            features['turn_ratio'] = 1.0
        
        # 10. 振幅因子
        amplitude = (high - low) / (close.shift(1) + 1e-10)
        features['amplitude'] = amplitude.iloc[-1]
        features['amplitude_ma5'] = amplitude.iloc[-5:].mean() if len(amplitude) >= 5 else amplitude.iloc[-1]
        
        # 改进B: 新增特征(资金流向/截面/基本面代理) — 11~23
        # OBV资金流向代理
        obv = (np.sign(close.diff().fillna(0)) * volume).fillna(0)
        obv_series = obv.cumsum()
        features['obv_change_5d'] = (obv_series.iloc[-1] - obv_series.iloc[-6]) / (abs(obv_series.iloc[-6]) + 1e-10) if len(df) >= 6 else 0
        ret_obv_5d = (obv_series.iloc[-1] - obv_series.iloc[-6]) / (abs(obv_series.iloc[-6]) + 1e-10) if len(df) >= 6 else 0
        features['obv_price_divergence'] = np.clip((ret_obv_5d - features['ret_5d']) * 5, -1, 1)
        
        # VPT量价趋势
        vpt = (volume * close.diff().fillna(0) / close.shift(1).fillna(close.iloc[0])).cumsum()
        features['vpt_change_5d'] = (vpt.iloc[-1] - vpt.iloc[-6]) / (abs(vpt.iloc[-6]) + 1e-10) if len(df) >= 6 else 0
        
        # 成交量加速度
        vol_ma5 = volume.iloc[-5:].mean() if len(df) >= 5 else volume.mean()
        vol_ma20 = volume.iloc[-20:].mean() if len(df) >= 20 else volume.mean()
        vol_ma5_prev = volume.iloc[-10:-5].mean() if len(df) >= 10 else volume.mean()
        features['vol_acceleration'] = (vol_ma5 - vol_ma5_prev) / (vol_ma5_prev + 1e-10)
        features['vol_ratio_10_20'] = vol_ma5 / (vol_ma20 + 1e-10)
        
        # 量价相关系数
        if len(df) >= 10:
            ret_10 = close.pct_change().iloc[-10:]
            vol_10 = volume.iloc[-10:]
            if ret_10.std() > 0 and vol_10.std() > 0:
                features['price_volume_corr'] = float(ret_10.corr(vol_10))
            else:
                features['price_volume_corr'] = 0.0
        else:
            features['price_volume_corr'] = 0.0
        
        # 波动率分位/偏度(截面代理)
        if len(returns) >= 60:
            vol_hist = returns.iloc[-60:]
            vol_recent = returns.iloc[-5:].std()
            features['vol_percentile_60d'] = float((vol_hist.rolling(5).std().dropna() <= vol_recent).mean()) if vol_recent > 0 else 0.5
            features['vol_skew_20_60'] = (returns.iloc[-20:].std() - returns.iloc[-60:].std()) / (returns.iloc[-60:].std() + 1e-10)
        else:
            features['vol_percentile_60d'] = 0.5
            features['vol_skew_20_60'] = 0.0
        
        # 成交量分位(截面代理)
        if len(volume) >= 60:
            vol_hist = volume.iloc[-60:]
            vol_recent = volume.iloc[-5:].mean()
            features['volume_percentile_60d'] = float((vol_hist <= vol_recent).mean())
        else:
            features['volume_percentile_60d'] = 0.5
        
        # 价格在60日区间位置(截面代理)
        if len(close) >= 60:
            h60 = close.iloc[-60:].max()
            l60 = close.iloc[-60:].min()
            features['price_position_60d'] = (cur - l60) / (h60 - l60 + 1e-10)
        else:
            features['price_position_60d'] = 0.5
        
        # 价格相对MA60(基本面估值代理)
        if len(df) >= 60:
            features['price_ma60_ratio'] = cur / ma60
        else:
            features['price_ma60_ratio'] = 1.0
        
        # 动量加速度
        features['ret_acceleration_5_20'] = features['ret_5d'] - features['ret_20d'] * 0.25
        
        # 风险调整收益(Sharpe proxy)
        if len(returns) >= 20:
            sharpe_proxy = returns.iloc[-20:].mean() / (returns.iloc[-20:].std() + 1e-10)
            features['risk_adjusted_return_20d'] = float(np.clip(sharpe_proxy, -2, 2))
        else:
            features['risk_adjusted_return_20d'] = 0.0
        
        # MFI资金流量指标(volume-weighted RSI)
        if len(df) >= 14:
            typical_price = (high + low + close) / 3.0
            raw_money_flow = typical_price * volume
            pos_flow = raw_money_flow[typical_price.diff() > 0].sum() if (typical_price.diff() > 0).any() else 0
            neg_flow = raw_money_flow[typical_price.diff() < 0].sum() if (typical_price.diff() < 0).any() else 0
            if neg_flow > 0:
                mfr = pos_flow / neg_flow
                features['mfi_14'] = 100.0 - 100.0 / (1.0 + mfr)
            else:
                features['mfi_14'] = 100.0
            features['mfi_norm'] = features['mfi_14'] / 100.0
        else:
            features['mfi_14'] = 50.0
            features['mfi_norm'] = 0.5
        
        # K线形态: 上影线/下影线比例
        if len(df) >= 1:
            upper_shadow = (high.iloc[-1] - max(close.iloc[-1], close.iloc[-2])) if len(df) >= 2 else 0
            lower_shadow = (min(close.iloc[-1], close.iloc[-2]) - low.iloc[-1]) if len(df) >= 2 else 0
            body = abs(close.iloc[-1] - close.iloc[-2]) if len(df) >= 2 else (close.iloc[-1] - close.iloc[0])
            features['upper_shadow_ratio'] = upper_shadow / (body + 1e-10)
            features['lower_shadow_ratio'] = lower_shadow / (body + 1e-10)
        else:
            features['upper_shadow_ratio'] = 0.5
            features['lower_shadow_ratio'] = 0.5
        
        # 成交量偏度(量分布形态,主力行为代理)
        if len(volume) >= 20:
            vol_20 = volume.iloc[-20:]
            features['volume_skewness'] = float(pd.Series(vol_20).skew())
        else:
            features['volume_skewness'] = 0.0

        # 12. 北向资金代理(量价背离+大单推断)
        if len(df) >= 20:
            ret_5 = features['ret_5d']
            vol_ratio_5_20 = features.get('vol_ratio_5_20', 1.0)
            # 放量上涨=外资流入特征, 缩量下跌=外资流出
            northbound = ret_5 * 2 + (vol_ratio_5_20 - 1) * 0.5
            features['northbound_proxy'] = float(np.clip(northbound, -1.5, 1.5))
            # 北向资金变化率(用连续5日量价背离)
            cum_divergence = 0.0
            for k in range(5):
                if len(df) > k + 1:
                    r = (close.iloc[-(k+1)] - close.iloc[-(k+2)]) / (close.iloc[-(k+2)] + 1e-10)
                    v = volume.iloc[-(k+1)] / (volume.iloc[-(k+2)] + 1e-10) - 1
                    cum_divergence += r * (1 + v)
            features['northbound_change_5d'] = float(np.clip(cum_divergence, -2, 2))
        else:
            features['northbound_proxy'] = 0.0
            features['northbound_change_5d'] = 0.0

        # 13. 融资余额变化代理(杠杆资金情绪)
        if len(df) >= 10:
            # 融资买入特征: 放量+高波动+连续上涨
            ret_10 = features['ret_10d']
            vol_ratio = features.get('vol_ratio_5_20', 1.0)
            margin_signal = ret_10 * 1.5 + (vol_ratio - 1) * 0.3
            features['margin_balance_proxy'] = float(np.clip(margin_signal, -1.5, 1.5))
            # 融资余额变化率(量价加速度)
            vol_acc = features.get('vol_acceleration', 0.0)
            features['margin_change_rate'] = float(np.clip(ret_10 * 2 + vol_acc * 0.5, -2, 2))
        else:
            features['margin_balance_proxy'] = 0.0
            features['margin_change_rate'] = 0.0

        # 14. 聪明钱指数(综合OBV背离+量价关系+位置)
        if len(df) >= 20:
            obv_div = features.get('obv_price_divergence', 0.0)
            pv_corr = features.get('price_volume_corr', 0.0)
            pos_60 = features.get('price_position_60d', 0.5)
            smart_money = obv_div * 0.4 + pv_corr * 0.3 + (pos_60 - 0.5) * 0.3
            features['smart_money_index'] = float(np.clip(smart_money * 2, -1, 1))
        else:
            features['smart_money_index'] = 0.0

        # 15. 资金流向强度(MFI变化率)
        mfi_cur = features.get('mfi_norm', 0.5)
        features['fund_flow_strength'] = float((mfi_cur - 0.5) * 2.0)

        # 16. 大单净流入代理(高量日价格方向)
        if len(df) >= 20:
            high_vol_days = volume.iloc[-20:] > volume.iloc[-20:].median() * 1.3
            if high_vol_days.sum() > 0:
                high_vol_ret = close.pct_change().iloc[-20:][high_vol_days].mean()
                features['large_order_flow'] = float(np.clip(high_vol_ret * 10, -1, 1))
            else:
                features['large_order_flow'] = 0.0
        else:
            features['large_order_flow'] = 0.0

        # 映射到训练时的特征名顺序
        if self.feature_names:
            feat_values = []
            for name in self.feature_names:
                feat_values.append(features.get(name, 0.0))
            return np.array([feat_values], dtype=np.float64)
        else:
            # fallback: 返回所有特征值
            return np.array([list(features.values())], dtype=np.float64)
    
    def _ml_predict(self, df: pd.DataFrame) -> Dict:
        """
        V2修复: 使用 XGBClassifier 进行预测
        
        原逻辑: XGBRegressor.predict() → 连续收益率 → 映射到 factor_value
        V2逻辑: XGBClassifier.predict_proba() → class_1 概率 → 直接作为 factor_value
        
        Returns:
            dict: {
                'factor_value': float,       # 上涨概率 (0~1, 0.5=中性)
                'factor_signal': str,        # BUY/SELL/HOLD
                'ml_confidence': float,      # ML 模型的置信度
                'pred_return': float,        # 上涨概率(兼容旧接口)
            }
        """
        if self.model is None:
            return None
        
        try:
            X = self._compute_ml_features(df)
            
            # 标准化（如果训练时保存了均值和标准差）
            if self.feature_means is not None and self.feature_stds is not None:
                X = (X - np.array(self.feature_means)) / (np.array(self.feature_stds) + 1e-10)
            
            # V2修复: 使用 predict_proba 获取上涨概率
            proba = self.model.predict_proba(X)[0]
            # proba 是 [class_0_prob, class_1_prob]
            prob_up = float(proba[1]) if len(proba) > 1 else 0.5
            
            # V2修复: 上涨概率直接作为 factor_value（0~1）
            factor_value = prob_up
            
            # 确定信号(V5.5: 降低阈值增强区分度)
            if factor_value > 0.53:
                factor_signal = 'BUY'
            elif factor_value < 0.47:
                factor_signal = 'SELL'
            else:
                factor_signal = 'HOLD'

            # V5.5: 置信度增强 — 更宽的范围
            ml_confidence = max(prob_up, 1 - prob_up)
            ml_confidence = 0.5 + (ml_confidence - 0.5) * 0.85  # 扩展到 0.5-0.925
            ml_confidence = np.clip(ml_confidence, 0.45, 0.92)
            
            return {
                'factor_value': factor_value,
                'factor_signal': factor_signal,
                'ml_confidence': ml_confidence,
                'pred_return': prob_up,  # V2修复: 现在是上涨概率而非收益率
            }
        except Exception as e:
            print(f"[FactorTower] ML预测异常: {e}")
            return None
    
    # ═══════════════════════════════════════════════════════════
    #  原有规则因子计算 (保留不变)
    # ═══════════════════════════════════════════════════════════

    def calculate_value_factors(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        估值因子 - 修正版：跟随趋势，而非错误反转
        - 高位（接近60日高点）= 看空（可能回调）
        - 低位（接近60日低点）= 看多（可能反弹）
        """
        recent_close = df['close'].iloc[-1]
        
        if len(df) >= 60:
            avg_close_60 = df['close'].iloc[-60:].mean()
            high_60 = df['close'].iloc[-60:].max()
            low_60 = df['close'].iloc[-60:].min()
            # 在60日区间的位置（0=低点，1=高点）
            if high_60 > low_60:
                position_60 = (recent_close - low_60) / (high_60 - low_60)
            else:
                position_60 = 0.5
        else:
            avg_close_60 = recent_close
            position_60 = 0.5
            
        if len(df) >= 20:
            avg_close_20 = df['close'].iloc[-20:].mean()
            high_20 = df['close'].iloc[-20:].max()
            low_20 = df['close'].iloc[-20:].min()
            if high_20 > low_20:
                position_20 = (recent_close - low_20) / (high_20 - low_20)
            else:
                position_20 = 0.5
        else:
            avg_close_20 = recent_close
            position_20 = 0.5
        
        # 趋势跟随：下跌看空，上涨看多
        # position_60 < 0.5（低位下跌）→ value_score < 0.5（看空）
        # position_60 > 0.5（高位上涨）→ value_score > 0.5（看多）
        value_score = 0.5 + (position_60 - 0.5) * 0.8 + (position_20 - 0.5) * 0.2
        value_score = np.clip(value_score, 0.2, 0.8)
        
        return {
            'position_60d': position_60,
            'position_20d': position_20,
            'value_score': value_score  # 低位>0.5看多，高位<0.5看空
        }
    
    def calculate_momentum_factors(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        动量因子 - 修正版：下跌看空，上涨看多
        - 中期动量 (20 日) 为主导
        - 短期反转仅作为辅助
        """
        close = df['close']
        
        mom_5 = close.iloc[-1] / close.iloc[-5] - 1 if len(df) >= 5 else 0
        mom_20 = close.iloc[-1] / close.iloc[-20] - 1 if len(df) >= 20 else 0
        mom_60 = close.iloc[-1] / close.iloc[-60] - 1 if len(df) >= 60 else 0
        
        # 主要信号：中期动量方向（20日）
        # 下跌→负信号（看空），上涨→正信号（看多）
        momentum_20d = mom_20 * 2.0  # 放大动量信号
        
        # 短期反转：仅作为辅助，减弱影响
        reversal_5d = -mom_5 * 0.3  # 减弱反转影响
        
        # 长期趋势
        trend_60d = mom_60 * 0.5
        
        # 综合动量信号（主要看中期方向）
        momentum_signal = momentum_20d + reversal_5d * 0.5 + trend_60d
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
        情绪因子 - 修正版：趋势跟随（上涨看多，下跌看空）
        """
        close = df['close']
        volume = df['volume']
        
        # 1. 近期价格趋势（主要信号）
        if len(df) >= 10:
            ret_5d = (close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] if len(df) >= 5 else 0
            ret_10d = (close.iloc[-1] - close.iloc[-10]) / close.iloc[-10]
            # 上涨→正信号（看多），下跌→负信号（看空）
            trend_signal = (ret_5d + ret_10d) * 5  # 放大趋势信号
        else:
            trend_signal = 0
        
        # 2. 成交量确认
        if len(df) >= 5:
            vol_avg_5 = volume.iloc[-5:].mean()
            vol_avg_20 = volume.iloc[-20:].mean() if len(df) >= 20 else vol_avg_5
            vol_change = vol_avg_5 / vol_avg_20 - 1 if vol_avg_20 > 0 else 0
            price_change_5d = close.iloc[-1] / close.iloc[-5] - 1 if len(df) >= 5 else 0
            
            # 放量上涨=看多，放量下跌=看空
            if vol_change > 0.2 and price_change_5d > 0.03:
                vol_signal = 0.3  # 放量上涨→看多
            elif vol_change > 0.2 and price_change_5d < -0.03:
                vol_signal = -0.3  # 放量下跌→看空
            else:
                vol_signal = 0
        else:
            vol_signal = 0
        
        # 3. 连续涨跌（动能确认）
        if len(df) >= 4:
            up_days = sum(1 for i in range(1, 4) if close.iloc[-i] > close.iloc[-i-1])
            # 连涨=看多，连跌=看空
            streak_signal = (up_days - 1.5) / 1.5  # -1到1
        else:
            streak_signal = 0
        
        # 综合情绪信号（趋势跟随）
        sentiment_signal = trend_signal * 0.6 + vol_signal * 0.3 + streak_signal * 0.1
        sentiment_score = 0.5 + sentiment_signal  # 0.5为中性
        sentiment_score = np.clip(sentiment_score, 0.2, 0.8)
        
        return {
            'position_20d': (close.iloc[-1] - close.iloc[-20:].min()) / (close.iloc[-20:].max() - close.iloc[-20:].min()) if len(df) >= 20 else 0.5,
            'volume_change': vol_change if len(df) >= 5 else 0,
            'reversal_signal': sentiment_signal,
            'sentiment_score': sentiment_score
        }
    
    def predict(self, df: pd.DataFrame) -> tuple:
        """
        因子塔预测 - V5.4 ML增强版
        
        优先使用 ML 模型预测，融合规则因子作为辅助。
        ML 模型权重取决于模型的验证方向准确率。
        
        Returns:
            signal: 预测信号 (-1 到 1)
            factor_contributions: 各因子贡献
            confidence: 置信度
        """
        # === V5.4: 尝试 ML 模型预测 ===
        ml_result = self._ml_predict(df) if self.model is not None else None
        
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
        weights = self.factor_weights.copy()
        
        # 1. 高波动环境：提高质量因子权重
        volatility_score = quality_factors.get('volatility_score', 0.5)
        if volatility_score < 0.5:
            weights['quality'] += 0.15
            weights['momentum'] -= 0.10
            weights['value'] -= 0.05
        
        # 2. 强趋势环境：提高动量因子权重
        mom_20 = momentum_factors.get('mom_20d', 0)
        if abs(mom_20) > 0.1:
            weights['momentum'] += 0.15
            weights['value'] -= 0.10
            weights['sentiment'] -= 0.05
        
        # 3. 极端估值：提高价值因子权重
        value_extreme = abs(value_factors.get('value_score', 0.5) - 0.5)
        if value_extreme > 0.3:
            weights['value'] += 0.15
            weights['sentiment'] -= 0.10
        
        # === 新增因子计算 ===
        technical_factors = self.calculate_technical_factors(df)
        money_flow_factors = self.calculate_money_flow_factors(df)
        volatility_factors = self.calculate_volatility_factors(df)
        valuation_factors = self.calculate_valuation_factors(df)
        advanced_technical_factors = self.calculate_advanced_technical_factors(df)
        market_structure_factors = self.calculate_market_structure_factors(df)
        
        # 归一化权重
        total_weight = sum(weights.values())
        weights = {k: v / total_weight for k, v in weights.items()}
        
        # === 加权综合 ===
        base_score = (
            value_score * weights['value'] * 0.8 +
            momentum_score * weights['momentum'] * 0.85 +
            quality_score * weights['quality'] * 0.8 +
            sentiment_score * weights['sentiment'] * 0.85
        )
        
        technical_score = technical_factors.get('technical_score', 0.5)
        money_flow_score = money_flow_factors.get('money_flow_score', 0.5)
        volatility_risk = volatility_factors.get('volatility_risk', 0.5)
        valuation_score = 1 - valuation_factors.get('pe_percentile', 0.5)
        advanced_tech_score = advanced_technical_factors.get('advanced_technical_score', 0.5)
        market_structure_score = market_structure_factors.get('market_structure_score', 0.5)
        
        new_factor_score = (
            technical_score * weights['technical'] * 0.8 +
            money_flow_score * weights['money_flow'] * 0.8 +
            (1 - volatility_risk) * 0.05 +
            valuation_score * 0.05 +
            advanced_tech_score * 0.08 +
            market_structure_score * 0.07
        )
        
        total_score = base_score + new_factor_score
        
        # === V5.5: ML 模型融合 (强化ML信号路径) ===
        ml_weight_used = 0.0
        if ml_result is not None:
            ml_value = ml_result['factor_value']
            ml_confidence = ml_result['ml_confidence']

            # ML 权重: 基于模型质量，最低30%确保ML信号不被淹没
            val_dir_acc = self.model_metadata.get('metrics', {}).get('val_dir_acc', 0.5)
            ml_weight = np.clip(val_dir_acc - 0.25, 0.30, 0.65)  # 30%~65%

            # 当ML高置信度(>0.65)时额外提升权重
            if ml_confidence > 0.65:
                ml_weight = min(ml_weight + 0.08, 0.70)
            ml_weight_used = ml_weight
            rule_weight = 1.0 - ml_weight

            # 融合 ML 和规则
            total_score = rule_weight * total_score + ml_weight * ml_value
        
        # 转换为信号 (-1 到 1)
        signal = (total_score - 0.5) * 3.0
        signal = max(-1.0, min(1.0, signal))
        
        # === 置信度计算 ===
        all_scores = [
            value_score, momentum_score, quality_score, sentiment_score,
            technical_score, money_flow_score, valuation_score,
            advanced_tech_score, market_structure_score
        ]
        
        consistency = 1 - np.std(all_scores) * 1.2
        
        data_quality = 1.0
        if value_factors.get('position_60d', 1) > 1.3 or value_factors.get('position_20d', 1) > 1.3:
            data_quality -= 0.08
        if momentum_factors.get('mom_60d', 0) < -0.2:
            data_quality -= 0.05
        
        factor_strength = max(abs(s - 0.5) for s in all_scores) * 2.5
        
        trend_confirm = 0.0
        bullish = sum(1 for s in all_scores if s > 0.5)
        bearish = sum(1 for s in all_scores if s < 0.5)
        if bullish >= 5:
            trend_confirm = 0.15
        elif bearish >= 5:
            trend_confirm = -0.15
        
        confidence = (
            consistency * 0.30 +
            data_quality * 0.25 +
            factor_strength * 0.25 +
            trend_confirm * 0.15 +
            0.05
        )
        confidence = np.clip(confidence, 0.45, 0.95)
        
        # === V5.5: ML置信度加成(强化) ===
        if ml_result is not None:
            ml_boost = (ml_confidence - 0.5) * 0.25
            confidence = np.clip(confidence + ml_boost, 0.45, 0.95)
        
        # === 构建 factor_contributions (V5.4 增加 ML 字段) ===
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
        
        # V5.4: 附加 ML 预测信息
        if ml_result is not None:
            factor_contributions['_ml'] = {
                'factor_value': ml_result['factor_value'],
                'factor_signal': ml_result['factor_signal'],
                'ml_confidence': ml_result['ml_confidence'],
                'pred_return': ml_result['pred_return'],
                'ml_weight': ml_weight_used,
                'model_type': self.model_type,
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
