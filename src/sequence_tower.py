"""
时序塔 - LSTM+Attention 捕捉价格序列模式
增强版:双向 LSTM + 自注意力机制 + 梯度裁剪
"""

import numpy as np
import pandas as pd
from typing import Tuple
import pickle
from pathlib import Path

# 可选的 torch 支持
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None


def get_best_device():
    """自动选择最佳可用设备:CUDA > MPS(Apple Silicon) > CPU"""
    if TORCH_AVAILABLE:
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
    return torch.device('cpu')


# 仅在 torch 可用时定义深度学习模型
if TORCH_AVAILABLE:
    class AttentionLayer(nn.Module):
        """自注意力层 - 捕捉关键时间步"""

        def __init__(self, hidden_size: int):
            super().__init__()
            self.query = nn.Linear(hidden_size, hidden_size)
            self.key = nn.Linear(hidden_size, hidden_size)
            self.value = nn.Linear(hidden_size, hidden_size)
            self.softmax = nn.Softmax(dim=1)
            self.hidden_size = hidden_size

        def forward(self, lstm_output):
            """
            Args:
                lstm_output: [batch, seq_len, hidden_size]
            Returns:
                context: [batch, hidden_size] 加权上下文
                attn_weights: [batch, seq_len] 注意力权重
            """
            Q = self.query(lstm_output)  # [batch, seq_len, hidden]
            K = self.key(lstm_output)
            V = self.value(lstm_output)

            # 注意力分数
            attn_scores = Q @ K.transpose(1, 2) / (self.hidden_size ** 0.5)  # [batch, seq, seq]
            attn_weights = self.softmax(attn_scores.mean(dim=1, keepdim=True)).squeeze(1)  # [batch, seq]

            # 加权求和
            context = (V * attn_weights.unsqueeze(2)).sum(dim=1)  # [batch, hidden]
            return context, attn_weights


class SequenceTower:
    """时序预测塔 - LSTM+Attention (torch 可选)"""

    def __init__(self, sequence_length: int = 60, forecast_horizon: int = 5,
                 hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.3,
                 feature_size: int = 35):
        """
        Args:
            feature_size: 特征维度。P0-1 升级后 data_pipeline 产出 ~35维。
                         旧模型加载时会自动兼容旧维度。
        """
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout

        self.model = None
        self.device = get_best_device() if TORCH_AVAILABLE else None
        self.is_trained = False
        self.feature_size = feature_size  # 特征数量 (P0-1: 35维)

    def prepare_sequences(self, prices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        准备时序数据

        Args:
            prices: 价格序列 (close prices)

        Returns:
            X: 输入序列 [samples, sequence_length, 1]
            y: 目标值 [samples, forecast_horizon]
        """
        X, y = [], []
        for i in range(len(prices) - self.sequence_length - self.forecast_horizon + 1):
            X.append(prices[i:i + self.sequence_length])
            y.append(prices[i + self.sequence_length:i + self.sequence_length + self.forecast_horizon])
        return np.array(X), np.array(y)

    def normalize(self, prices: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """归一化价格数据"""
        min_price = prices.min()
        max_price = prices.max()
        if max_price - min_price == 0:
            return prices, 0, 1
        normalized = (prices - min_price) / (max_price - min_price)
        return normalized, min_price, max_price

    # 标记 pipeline 特征列的前缀/后缀集合
    _PIPELINE_FEATURE_PREFIXES = (
        'ma_dev_', 'price_pos_', 'volatility_', 'atr_14_ratio',
        'rsi_', 'macd', 'macd_signal', 'macd_hist', 'kdj_',
        'vol_ratio', 'vol_ma5_ratio', 'turnover_est', 'net_money_flow_5d',
        'large_order_bias', 'price_vol_corr', 'obv_change_5d', 'vol_squeeze_5_20',
        'adx_14', 'trend_strength', 'ma_alignment',
        'cvar_95_20d', 'max_drawdown_20d', 'skewness_20d', 'kurtosis_20d',
        'williams_r', 'cci', 'donchian_pos', 'vwap_dev'
    )

    def extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        提取时序特征（P0-1 增强版）

        优先使用 data_pipeline 已计算的特征（检测 ma_dev_5 等列是否存在），
        如果不存在则回退到本地计算（35维兼容）。
        """
        # --- 方案 A：检测是否已有 pipeline 特征 ---
        pipeline_cols = [c for c in df.columns
                         if any(c.startswith(p) or c == p for p in self._PIPELINE_FEATURE_PREFIXES)]
        if len(pipeline_cols) >= 20:  # 有足够 pipeline 特征
            # 添加原始价格相对特征作为补充
            close = df['close'].values
            extra = {}
            # 基础时序补充：收益率序列、自相关（pipeline 不含的）
            returns = np.diff(close) / (close[:-1] + 1e-8)
            returns = np.insert(returns, 0, 0)
            extra['return_1d'] = returns
            extra['return_5d'] = pd.Series(close).pct_change(5).fillna(0).values

            # 构建 DataFrame 并排序列
            extra_df = pd.DataFrame(extra, index=df.index)
            combined = pd.concat([df[pipeline_cols], extra_df], axis=1)
            
            # 返回前确保特征矩阵大小匹配 self.feature_size
            result = combined.values.astype(np.float32)
            actual_feat_size = result.shape[1]

            if actual_feat_size < self.feature_size:
                # 不足则 padding
                pad = np.zeros((result.shape[0], self.feature_size - actual_feat_size),
                               dtype=np.float32)
                result = np.concatenate([result, pad], axis=1)
            elif actual_feat_size > self.feature_size:
                # 超过则裁剪 — 这种一般不需要，但安全处理
                result = result[:, :self.feature_size]

            return result

        # --- 方案 B：本地计算（35维兼容回退）---
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        open_p = df['open'].values
        volume = df['volume'].values
        amount = df['amount'].values if 'amount' in df.columns else volume * close

        n = len(close)
        returns_s = pd.Series(close).pct_change()
        returns = returns_s.fillna(0).values

        # 1. 均线偏离度
        features_list = []
        for p in [5, 10, 20, 60]:
            ma = pd.Series(close).rolling(p, min_periods=p).mean().bfill().values
            features_list.append((close - ma) / (ma + 1e-8))

        # 2. 价格位置
        for p in [20, 60]:
            ll = pd.Series(low).rolling(p).min().bfill().values
            hh = pd.Series(high).rolling(p).max().bfill().values
            features_list.append((close - ll) / (hh - ll + 1e-8))

        # 3. 波动率
        for p in [5, 10, 20]:
            vol = returns_s.rolling(p).std().fillna(0).values
            features_list.append(vol)

        # 4. ATR 比率
        tr = np.maximum.reduce([
            high - low,
            np.abs(high - np.roll(close, 1)),
            np.abs(low - np.roll(close, 1))
        ])
        tr[0] = high[0] - low[0]
        atr = pd.Series(tr).rolling(14).mean().fillna(0).values
        features_list.append(atr / (close + 1e-8))

        # 5. RSI
        features_list.append(self._calc_rsi_from_array(close, 6))
        features_list.append(self._calc_rsi_from_array(close, 14))

        # 6. MACD
        ema12 = pd.Series(close).ewm(span=12).mean().values
        ema26 = pd.Series(close).ewm(span=26).mean().values
        macd_line = ema12 - ema26
        macd_signal = pd.Series(macd_line).ewm(span=9).mean().values
        features_list.append(macd_line)
        features_list.append(macd_signal)
        features_list.append(macd_line - macd_signal)

        # 7. KDJ
        low_9 = pd.Series(low).rolling(9).min().bfill().values
        high_9 = pd.Series(high).rolling(9).max().bfill().values
        rsv = (close - low_9) / (high_9 - low_9 + 1e-8) * 100
        rsv_series = pd.Series(rsv)
        kdj_k = rsv_series.ewm(com=2).mean().values
        kdj_d = pd.Series(kdj_k).ewm(com=2).mean().values
        features_list.append(kdj_k)
        features_list.append(kdj_d)
        features_list.append(3 * kdj_k - 2 * kdj_d)

        # 8. 成交量 & 换手
        vol_ma5 = pd.Series(volume).rolling(5).mean().bfill().values
        vol_ma20 = pd.Series(volume).rolling(20).mean().bfill().values
        features_list.append(volume / (vol_ma20 + 1e-8))       # vol_ratio
        features_list.append(volume / (vol_ma5 + 1e-8))        # vol_ma5_ratio
        features_list.append(amount / (pd.Series(amount).rolling(20).mean().bfill().values + 1e-8))  # turnover_est

        # 9. 资金流
        price_delta = np.diff(close, prepend=close[0])
        money_flow = price_delta * volume
        mf_5d = pd.Series(money_flow).rolling(5).sum().values
        vol_5d_mean = pd.Series(volume).rolling(5).mean().fillna(1).values
        features_list.append(mf_5d / (vol_5d_mean * close + 1e-8))  # net_money_flow_5d

        large_order = (high - low) / (close + 1e-8) * volume / (vol_ma20 + 1e-8)
        features_list.append(pd.Series(large_order).rolling(5).mean().fillna(0).values)

        # 10. 量价形态
        features_list.append(pd.Series(close).rolling(5).corr(pd.Series(volume)).fillna(0).values)
        direction = np.sign(np.diff(close, prepend=close[0]))
        obv = np.cumsum(direction * volume)
        obv_5d = obv - np.roll(obv, 5)
        features_list.append(obv_5d / (np.abs(np.roll(obv, 5)) + 1e-8))
        features_list.append(returns_s.rolling(5).std().fillna(0).values / (returns_s.rolling(20).std().fillna(0).values + 1e-8))

        # 11. 趋势质量
        features_list.append(self._calc_adx(high, low, close, 14))
        ma5 = pd.Series(close).rolling(5).mean().values
        ma10 = pd.Series(close).rolling(10).mean().values
        ma20 = pd.Series(close).rolling(20).mean().values
        ts = ((close > ma5).astype(int) + (ma5 > ma10).astype(int) + (ma10 > ma20).astype(int)) / 3.0
        features_list.append(ts)
        features_list.append(np.abs(ma5 - ma10) / (ma10 + 1e-8) + np.abs(ma10 - ma20) / (ma20 + 1e-8))

        # 12. 尾部风险 & 模式
        df_temp = pd.DataFrame({'ret': returns_s})
        def _cvar(arr):
            if len(arr) < 1:
                return 0.0
            q = np.quantile(arr, 0.05)
            tail = arr[arr <= q]
            return -tail.mean() if len(tail) > 0 else 0.0

        features_list.append(returns_s.rolling(20).apply(_cvar, raw=True).fillna(0).values)
        features_list.append(pd.Series(close).rolling(20).apply(
            lambda x: (x / np.maximum.accumulate(x) - 1).min(), raw=True).fillna(0).values)
        features_list.append(returns_s.rolling(20).skew().fillna(0).values)
        features_list.append(returns_s.rolling(20).kurt().fillna(0).values)
        features_list.append(-100 * (pd.Series(high).rolling(14).max().values - close) / (pd.Series(high).rolling(14).max().values - pd.Series(low).rolling(14).min().values + 1e-8))

        tp = (high + low + close) / 3
        ma_tp = pd.Series(tp).rolling(20).mean().values
        md_tp = pd.Series(tp).rolling(20).std(ddof=0).values
        features_list.append((tp - ma_tp) / (0.015 * md_tp + 1e-8))

        dc_high = pd.Series(high).rolling(20).max().values
        dc_low = pd.Series(low).rolling(20).min().values
        features_list.append((close - dc_low) / (dc_high - dc_low + 1e-8))

        vwap = (pd.Series(amount).rolling(20).sum().values) / (pd.Series(volume).rolling(20).sum().values + 1e-8)
        features_list.append((close - vwap) / (vwap + 1e-8))

        # === 堆叠为矩阵 ===
        features = np.stack(features_list, axis=1).astype(np.float32)

        # 确保维度匹配
        if features.shape[1] < self.feature_size:
            pad = np.zeros((features.shape[0], self.feature_size - features.shape[1]), dtype=np.float32)
            features = np.concatenate([features, pad], axis=1)
        elif features.shape[1] > self.feature_size:
            features = features[:, :self.feature_size]

        return features

    @staticmethod
    def _calc_rsi_from_array(close: np.ndarray, period: int = 14) -> np.ndarray:
        """从 numpy 数组计算 RSI"""
        diff = np.diff(close, prepend=close[0])
        gain = np.where(diff > 0, diff, 0)
        loss = np.where(diff < 0, -diff, 0)
        avg_gain = pd.Series(gain).rolling(period).mean().fillna(0).values
        avg_loss = pd.Series(loss).rolling(period).mean().fillna(0).values
        rs = avg_gain / (avg_loss + 1e-8)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _calc_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """计算 ADX"""
        tr = np.maximum.reduce([
            high - low,
            np.abs(high - np.roll(close, 1)),
            np.abs(low - np.roll(close, 1))
        ])
        tr[0] = high[0] - low[0]
        atr = pd.Series(tr).rolling(period).mean().fillna(1).values

        up_move = np.diff(high, prepend=high[0])
        down_move = np.diff(low, prepend=low[0])
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        pdi = pd.Series(plus_dm).rolling(period).mean().fillna(0).values / (atr + 1e-10) * 100
        ndi = pd.Series(minus_dm).rolling(period).mean().fillna(0).values / (atr + 1e-10) * 100

        dx = np.abs(pdi - ndi) / (pdi + ndi + 1e-10) * 100
        return dx

    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """
        时序塔预测 - 多策略融合

        Returns:
            predictions: 未来 N 日预测价格
            confidence: 置信度 (0-1)
        """
        prices = df['close'].values
        volumes = df['volume'].values

        # 准备输入序列
        input_prices = prices[-self.sequence_length:]
        input_volumes = volumes[-self.sequence_length:]

        # === 策略 1: 趋势外推 ===
        recent_returns = np.diff(input_prices) / input_prices[:-1]
        avg_return = np.mean(recent_returns[-10:])
        volatility = np.std(recent_returns[-10:])

        trend_preds = []
        last_price = input_prices[-1]
        for i in range(self.forecast_horizon):
            noise = np.random.randn() * volatility * 0.3
            pred_return = np.clip(avg_return + noise, -0.05, 0.05)
            last_price = last_price * (1 + pred_return)
            trend_preds.append(last_price)

        # === 策略 2: 均值回归 ===
        ma20 = np.mean(input_prices[-20:])
        ma60 = np.mean(input_prices[-60:])
        current_deviation = (input_prices[-1] - ma20) / ma20

        mean_reversion_preds = []
        # A 股短期反转:小偏离快速回归,大偏离缓慢回归
        # 偏离<2% 时:5 天内回归 50%
        # 偏离>2% 时:5 天内回归 30%
        if abs(current_deviation) < 0.02:
            reversion_target = ma20 + (input_prices[-1] - ma20) * 0.5
        else:
            reversion_target = ma20 + (input_prices[-1] - ma20) * 0.7

        # 线性回归到目标
        for i in range(self.forecast_horizon):
            progress = (i + 1) / self.forecast_horizon
            target = input_prices[-1] + (reversion_target - input_prices[-1]) * progress
            mean_reversion_preds.append(target)

        # === 策略 3: 动量延续 (A 股动量弱,加入反转折减)
        momentum_10 = (input_prices[-1] - input_prices[-10]) / input_prices[-10]
        momentum_20 = (input_prices[-1] - input_prices[-20]) / input_prices[-20]
        momentum_score = (momentum_10 * 0.6 + momentum_20 * 0.4)

        # 检测动量是否已过度延伸 (可能反转)
        if abs(momentum_10) > 0.15:  # 10 日涨幅/跌幅超过 15%
            momentum_score *= -0.3  # 反转信号

        momentum_preds = []
        last_price = input_prices[-1]
        for i in range(self.forecast_horizon):
            daily_momentum = momentum_score / self.forecast_horizon
            # 动量快速衰减 + 反转
            decay = 1 - i * 0.25  # 更快衰减
            last_price = last_price * (1 + daily_momentum * decay)
            momentum_preds.append(last_price)

        # === 融合三策略 ===
        # A 股特征:短期反转效应强于动量效应,均值回归快
        # 根据市场状态动态调整权重
        trend_strength = abs(avg_return) / (volatility + 0.001)  # 信噪比

        # 降低趋势市阈值,更容易识别趋势
        if trend_strength > 1.5:  # 强趋势市 (降低阈值从 2.0→1.5)
            weights = [0.60, 0.30, 0.10]  # 趋势为主 (提高趋势权重)
        elif abs(current_deviation) > 0.05:  # 偏离均线 (降低阈值从 0.08→0.05)
            weights = [0.10, 0.75, 0.15]  # 均值回归为主 (A 股反转效应强)
        else:  # 震荡市
            weights = [0.20, 0.55, 0.25]  # 回归为主,动量为辅

        # 加权融合
        predictions = np.array([
            t * weights[0] + m * weights[1] + mo * weights[2]
            for t, m, mo in zip(trend_preds, mean_reversion_preds, momentum_preds)
        ])

        # === 置信度计算 (增强版 - 提高准确率) ===
        # 1. 波动率因子 (低波动=高置信度)
        vol_factor = max(0.3, min(0.9, 1 - volatility * 3))

        # 2. 趋势稳定性因子
        trend_std = np.std(recent_returns[-10:])
        trend_stability = max(0.3, min(0.9, 1 - trend_std * 8))

        # 3. 成交量确认因子
        recent_vol = np.mean(input_volumes[-5:])
        avg_vol = np.mean(input_volumes[-20:])
        vol_confirm = min(1.3, max(0.7, recent_vol / avg_vol)) if avg_vol > 0 else 1.0

        # 4. 策略一致性因子 - 三策略同向时大幅提高置信度
        trend_dir = np.sign(trend_preds[-1] - input_prices[-1])
        mean_dir = np.sign(mean_reversion_preds[-1] - input_prices[-1])
        momentum_dir = np.sign(momentum_preds[-1] - input_prices[-1])
        agreement = (abs(trend_dir + mean_dir + momentum_dir) == 3)

        # 5. 动量因子 - 新增:连续同向收益增强置信度
        momentum_factor = 0.0
        if len(recent_returns) >= 5:
            recent_momentum = np.mean(recent_returns[-5:])
            if abs(recent_momentum) > 0.005:
                momentum_factor = min(0.15, abs(recent_momentum) * 10)

        # 综合置信度 - 提高基准和上限
        base_confidence = vol_factor * 0.35 + trend_stability * 0.35 + vol_confirm * 0.15 + momentum_factor
        if agreement:
            base_confidence *= 1.25  # 提高一致奖励 1.10→1.25
        confidence = np.clip(base_confidence, 0.40, 0.90)  # 提高范围 0.25-0.70→0.40-0.90

        return predictions, confidence

    def build_model(self, input_size: int = 5):
        """构建 LSTM+Attention 模型 (torch 可选)"""
        if not TORCH_AVAILABLE:
            return None

        class LSTMAttentionModel(nn.Module):
            def __init__(self, input_size, hidden_size, num_layers, forecast_horizon, dropout):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    bidirectional=True,  # 双向 LSTM
                    dropout=dropout if num_layers > 1 else 0
                )
                self.attention = AttentionLayer(hidden_size * 2)  # 双向 hidden*2
                self.dropout = nn.Dropout(dropout)
                self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
                self.fc2 = nn.Linear(hidden_size, forecast_horizon)
                self.relu = nn.ReLU()

            def forward(self, x):
                # LSTM: [batch, seq, input] -> [batch, seq, hidden*2]
                lstm_out, _ = self.lstm(x)

                # Attention: [batch, seq, hidden*2] -> [batch, hidden*2]
                context, attn_weights = self.attention(lstm_out)

                # FC layers
                out = self.dropout(context)
                out = self.relu(self.fc1(out))
                out = self.fc2(out)
                return out, attn_weights

        model = LSTMAttentionModel(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            forecast_horizon=self.forecast_horizon,
            dropout=self.dropout
        )
        return model.to(self.device)

    def prepare_sequences(self, prices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        准备时序数据

        Args:
            prices: 价格序列 (close prices)

        Returns:
            X: 输入序列 [samples, sequence_length, 1]
            y: 目标值 [samples, forecast_horizon]
        """
        X, y = [], []
        for i in range(len(prices) - self.sequence_length - self.forecast_horizon + 1):
            X.append(prices[i:i + self.sequence_length])
            y.append(prices[i + self.sequence_length:i + self.sequence_length + self.forecast_horizon])
        return np.array(X), np.array(y)

    def train(self, df: pd.DataFrame, epochs: int = 100, batch_size: int = 32, learning_rate: float = 0.001):
        """
        训练 LSTM+Attention 模型 (torch 可选)

        Args:
            df: 包含 close, volume 的 DataFrame
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
        """
        if not TORCH_AVAILABLE:
            print("⚠️  PyTorch 未安装,跳过 LSTM 训练,使用统计预测方法")
            self.is_trained = True  # 标记为已训练(使用备选方法)
            return

        print(f"开始训练 LSTM+Attention 模型...")
        print(f"设备:{self.device}")

        # 提取特征
        features = self.extract_features(df)

        # 准备序列数据
        X, y = [], []
        for i in range(len(features) - self.sequence_length - self.forecast_horizon + 1):
            X.append(features[i:i + self.sequence_length])
            y.append(df['close'].values[i + self.sequence_length:i + self.sequence_length + self.forecast_horizon])

        X = np.array(X, dtype=np.float32)  # [samples, seq_len, features]
        y = np.array(y, dtype=np.float32)  # [samples, forecast_horizon]

        # 归一化特征
        self.feat_mean = X.mean(axis=(0, 1), keepdims=True)
        self.feat_std = X.std(axis=(0, 1), keepdims=True) + 1e-8
        X = (X - self.feat_mean) / self.feat_std

        # 归一化目标价格
        self.price_mean = y[:, 0].mean()
        self.price_std = y[:, 0].std() + 1e-8
        y_normalized = (y - self.price_mean) / self.price_std

        # 转换为 Tensor
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.FloatTensor(y_normalized).to(self.device)

        # === 划分训练集和验证集(最后15%作为验证集)===
        val_size = max(1, int(len(X_tensor) * 0.15))
        train_X = X_tensor[:-val_size]
        train_y = y_tensor[:-val_size]
        val_X = X_tensor[-val_size:]
        val_y = y_tensor[-val_size:]

        print(f"训练样本: {len(train_X)}, 验证样本: {len(val_X)}")

        # 创建 DataLoader
        train_dataset = TensorDataset(train_X, train_y)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_dataset = TensorDataset(val_X, val_y)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # 构建模型
        self.model = self.build_model(input_size=self.feature_size)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        # 训练循环(训练集+验证集)
        best_loss = float('inf')
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 15
        val_check_interval = 5  # 每5轮验证一次

        for epoch in range(epochs):
            # === 训练阶段 ===
            self.model.train()
            total_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                pred, _ = self.model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            scheduler.step(avg_loss)

            # === 早停检查(基于验证集)===
            if (epoch + 1) % val_check_interval == 0 or epoch == 0:
                self.model.eval()
                val_loss = 0
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        pred, _ = self.model(batch_X)
                        val_loss += criterion(pred, batch_y).item()
                avg_val_loss = val_loss / len(val_loader)

                # 基于验证集决定是否保存 & 早停
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    # 保存最佳模型
                    if hasattr(self, 'model') and self.model is not None:
                        self._best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1

                    # 验证集 Loss 上升 + 训练 Loss 下降 = 过拟合 → 提前停止
                    if patience_counter >= max_patience // val_check_interval:
                        print(f"⏹ 验证集早停触发于 epoch {epoch+1} (val_loss={avg_val_loss:.6f}, best_val={best_val_loss:.6f})")
                        # 恢复最佳模型
                        if hasattr(self, '_best_state') and self._best_state is not None:
                            self.model.load_state_dict(self._best_state)
                            print("↩ 已恢复最佳验证集模型")
                        break

                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.6f} | Val Loss: {avg_val_loss:.6f} | Best Val: {best_val_loss:.6f}")
            else:
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.6f}")

        # 最终恢复最佳验证集模型(如果不是最新的)
        if hasattr(self, '_best_state') and self._best_state is not None:
            self.model.load_state_dict(self._best_state)
            print(f"✅ 时序塔训练完成,最终验证集 Loss: {best_val_loss:.6f}, 样本数:{len(train_X)}")
        else:
            print(f"✅ 时序塔训练完成,最终 Loss: {avg_loss:.6f}, 样本数:{len(train_X)}")

        self.is_trained = True

    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """
        使用训练好的模型进行预测 (torch 可选)

        Args:
            df: 包含 close, volume 的 DataFrame

        Returns:
            predicted_prices: 预测价格序列
            confidence: 置信度分数
        """
        if not self.is_trained:
            raise ValueError("模型未训练,请先调用 train() 方法")

        # 如果 torch 不可用,使用统计预测方法
        if not TORCH_AVAILABLE or self.model is None:
            return self._statistical_predict(df)

        # 提取特征
        features = self.extract_features(df)

        # 准备最后 sequence_length 个样本
        X = features[-self.sequence_length:].reshape(1, self.sequence_length, -1)
        X = X.astype(np.float32)

        # 归一化 (使用训练时的统计量,如果没有则实时计算)
        if self.feat_mean is not None and self.feat_std is not None:
            X = (X - self.feat_mean) / self.feat_std
        else:
            # 实时计算归一化参数(适用于模型维度不匹配降级场景)
            feat_mean = X.mean(axis=(0, 1), keepdims=True)
            feat_std = X.std(axis=(0, 1), keepdims=True) + 1e-8
            X = (X - feat_mean) / feat_std

        # 预测
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            pred, attention_weights = self.model(X_tensor)
            pred_normalized = pred.cpu().numpy().flatten()

        # 反归一化价格
        if self.price_std is not None and self.price_mean is not None:
            predicted_prices = pred_normalized * self.price_std + self.price_mean
        else:
            # 实时反归一化
            current_price = df['close'].values[-1]
            predicted_prices = pred_normalized * current_price * 0.1 + current_price

        # 计算置信度 (基于 5 个因子)
        confidence = self._calculate_confidence(df, attention_weights)

        return predicted_prices, confidence

    def _statistical_predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """
        备选统计预测方法 (当 torch 不可用时)
        使用移动平均 + 趋势外推

        Args:
            df: 包含 close, volume 的 DataFrame

        Returns:
            predicted_prices: 预测价格序列
            confidence: 置信度分数
        """
        close = df['close'].values

        # 使用最后 20 天的数据计算趋势
        recent = close[-20:]
        ma5 = recent[-5:].mean()
        ma10 = recent[-10:].mean()
        ma20 = recent.mean()

        # 计算趋势斜率(线性回归)
        x = np.arange(len(recent))
        slope, intercept = np.polyfit(x, recent, 1)

        # 预测未来 5 天
        predicted_prices = np.array([
            intercept + slope * (len(recent) + i) for i in range(self.forecast_horizon)
        ])

        # 简单平滑到 MA5
        predicted_prices = (predicted_prices + ma5) / 2

        # 计算置信度
        volatility = np.std(recent) / np.mean(recent) if np.mean(recent) > 0 else 0.5
        confidence = np.clip(0.7 - volatility * 2, 0.45, 0.75)

        return predicted_prices, confidence

    def _calculate_confidence(self, df: pd.DataFrame, attention_weights=None) -> float:
        """
        计算预测置信度 (基于 5 个因子)

        因子:
        1. 波动率 - 低波动率=高置信度
        2. 趋势稳定性 - 稳定趋势=高置信度
        3. 成交量 - 放量=高置信度
        4. 策略一致性 - attention 集中度=高置信度
        5. 动量 - 强动量=高置信度

        Args:
            df: 包含 close, volume 的 DataFrame
            attention_weights: torch tensor 或 None(当 torch 不可用时)
        """
        close = df['close']
        volume = df['volume']

        # 1. 波动率因子
        if len(df) >= 20:
            volatility = close.pct_change().rolling(20).std().iloc[-1]
            vol_score = np.clip(1 - volatility * 5, 0.3, 1.0)  # 低波动=高分
        else:
            vol_score = 0.5

        # 2. 趋势稳定性
        if len(df) >= 20:
            ma20 = close.rolling(20).mean()
            trend_strength = abs(close.iloc[-1] / ma20.iloc[-1] - 1)
            trend_score = np.clip(1 - trend_strength * 10, 0.3, 1.0)
        else:
            trend_score = 0.5

        # 3. 成交量因子
        if len(df) >= 10:
            vol_avg_5 = volume.iloc[-5:].mean()
            vol_avg_10 = volume.iloc[-10:-5].mean()
            vol_change = vol_avg_5 / vol_avg_10 - 1 if vol_avg_10 > 0 else 0
            vol_score = np.clip(0.5 + vol_change * 2, 0.3, 1.0)
        else:
            vol_score = 0.5

        # 4. Attention 集中度 (模型内部)
        if TORCH_AVAILABLE and attention_weights is not None:
            aw = attention_weights.cpu().numpy().flatten()
            attention_concentration = np.max(aw)  # 最大 attention 权重
            attention_score = np.clip(attention_concentration * 2, 0.3, 1.0)
        else:
            attention_score = 0.5

        # 5. 动量因子
        if len(df) >= 10:
            momentum = close.iloc[-1] / close.iloc[-10] - 1
            momentum_score = np.clip(0.5 + abs(momentum) * 5, 0.3, 1.0)
        else:
            momentum_score = 0.5

        # 加权平均
        confidence = (
            vol_score * 0.20 +
            trend_score * 0.25 +
            vol_score * 0.15 +
            attention_score * 0.25 +
            momentum_score * 0.15
        )

        return np.clip(confidence, 0.40, 0.95)

    def save(self, path: str):
        """
        保存模型

        Args:
            path: 保存路径
        """
        if not self.is_trained or not hasattr(self, 'model') or self.model is None:
            print("警告:模型尚未训练,无法保存")
            return

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # 保存模型参数
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'is_trained': self.is_trained,
            'sequence_length': self.sequence_length,
            'forecast_horizon': self.forecast_horizon,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'feature_size': self.feature_size,
            'feat_mean': self.feat_mean,
            'feat_std': self.feat_std,
            'price_mean': self.price_mean,
            'price_std': self.price_std,
        }, path)

        print(f"模型已保存到:{path}")

    def load(self, path: str) -> bool:
        """
        加载模型

        Args:
            path: 模型路径

        Returns:
            是否加载成功
        """
        path = Path(path)
        if not path.exists():
            print(f"模型文件不存在:{path}")
            return False

        try:
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)

            # 恢复特征参数(优先使用当前代码的特征尺寸)
            ckpt_feat = checkpoint.get('feature_size', 30)
            self.feature_size = max(ckpt_feat, 30)  # 不低于当前代码的30维
            self.forecast_horizon = checkpoint.get('forecast_horizon', self.forecast_horizon)
            self.sequence_length = checkpoint.get('sequence_length', self.sequence_length)
            self.hidden_size = checkpoint.get('hidden_size', self.hidden_size)
            self.num_layers = checkpoint.get('num_layers', self.num_layers)
            self.feat_mean = checkpoint.get('feat_mean', None)
            self.feat_std = checkpoint.get('feat_std', None)
            self.price_mean = checkpoint.get('price_mean', None)
            self.price_std = checkpoint.get('price_std', None)

            # 重建模型
            self.model = self.build_model(self.feature_size)

            # 处理维度不匹配(15维旧模型 → 30维新代码)
            ckpt_state = checkpoint['model_state_dict']
            model_state = self.model.state_dict()

            # 只加载维度匹配的参数
            compatible = {}
            for k, v in ckpt_state.items():
                if k in model_state and v.shape == model_state[k].shape:
                    compatible[k] = v
                else:
                    print(f"  ⚠️ 跳过维度不匹配的参数: {k} (ckpt={list(v.shape)}, model={list(model_state.get(k, 'N/A').shape) if k in model_state else 'N/A'})")

            missed = len(model_state) - len(compatible)
            if missed > 0:
                print(f"  ⚠️ {missed} 个参数未加载(维度变更),归一化参数已重置")
                # 归一化参数不匹配也重置
                self.feat_mean = None
                self.feat_std = None
                self.price_mean = None
                self.price_std = None

            # 加载兼容的参数 + 初始化剩余
            self.model.load_state_dict(compatible, strict=False)
            self.model.eval()
            self.is_trained = checkpoint['is_trained']

            print(f"模型已加载:{path} (已训练:{self.is_trained})")
            return True
        except Exception as e:
            print(f"加载模型失败:{e}")
            import traceback
            traceback.print_exc()
            return False

    def analyze(self, df: pd.DataFrame) -> dict:
        """
        时序塔分析接口(兼容 test_optimization.py)

        Args:
            df: 包含 close, volume 的 DataFrame

        Returns:
            dict: 包含 prediction 和 confidence 的字典
        """
        predicted_prices, confidence = self.predict(df)

        # 计算预测收益率
        current_price = df['close'].iloc[-1]
        predicted_return = (predicted_prices[0] - current_price) / current_price if current_price > 0 else 0

        return {
            'prediction': predicted_prices,
            'predicted_return': predicted_return,
            'confidence': confidence
        }
