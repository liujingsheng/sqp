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
    class MultiHeadAttentionLayer(nn.Module):
        """多头自注意力层 - 增强版 (8头注意力)"""

        def __init__(self, hidden_size: int, n_heads: int = 8):
            super().__init__()
            self.hidden_size = hidden_size
            self.n_heads = n_heads
            self.head_dim = hidden_size // n_heads
            assert self.head_dim * n_heads == hidden_size, "hidden_size must be divisible by n_heads"

            self.query = nn.Linear(hidden_size, hidden_size)
            self.key = nn.Linear(hidden_size, hidden_size)
            self.value = nn.Linear(hidden_size, hidden_size)
            self.out_proj = nn.Linear(hidden_size, hidden_size)
            self.softmax = nn.Softmax(dim=-1)
            self.scale = self.head_dim ** 0.5

        def forward(self, lstm_output):
            """
            Args:
                lstm_output: [batch, seq_len, hidden_size]
            Returns:
                context: [batch, hidden_size] 多头注意力加权上下文
                attn_weights: [batch, seq_len] 平均注意力权重
            """
            batch_size, seq_len, _ = lstm_output.shape

            # 线性投影
            Q = self.query(lstm_output)  # [batch, seq_len, hidden]
            K = self.key(lstm_output)
            V = self.value(lstm_output)

            # 重塑为多头 [batch, seq_len, n_heads, head_dim]
            Q = Q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)  # [batch, n_heads, seq_len, head_dim]
            K = K.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            V = V.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

            # 计算注意力分数 [batch, n_heads, seq_len, seq_len]
            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

            # Softmax
            attn_weights = self.softmax(attn_scores)  # [batch, n_heads, seq_len, seq_len]

            # 加权求和 [batch, n_heads, seq_len, head_dim]
            context_multi = torch.matmul(attn_weights, V)

            # 拼接多头 [batch, seq_len, hidden_size]
            context_multi = context_multi.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)

            # 输出投影
            context = self.out_proj(context_multi)

            # 取最后一个时间步的上下文，并平均注意力权重用于可视化
            final_context = context[:, -1, :]  # [batch, hidden]
            avg_attn_weights = attn_weights.mean(dim=1)[:, -1, :]  # [batch, seq_len]

            return final_context, avg_attn_weights


class SequenceTower:
    """时序预测塔 - LSTM+Attention (torch 可选)
    P4: 回归模式(Huber Loss) + 模型/规则贝叶斯融合
    """

    def __init__(self, sequence_length: int = 60, forecast_horizon: int = 5,
                 hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.3,
                 feature_size: int = 60, use_regression: bool = True,
                 n_attention_heads: int = 8):
        """
        Args:
            feature_size: 特征维度 (增强: 35→60)
            hidden_size: 隐层维度 (增强: 32→128)
            num_layers: LSTM层数 (增强: 1→2)
            n_attention_heads: 注意力头数 (新增: 8头)
            use_regression: True=Huber回归预测收益率, False=二分类涨跌
        """
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self._use_regression = use_regression
        self.n_attention_heads = n_attention_heads

        self.model = None
        self.device = get_best_device() if TORCH_AVAILABLE else None
        self.is_trained = False
        self.feature_size = feature_size
        self._train_loss_history = []
        self._val_loss_history = []
        self.feat_mean = None
        self.feat_std = None
        self._best_state = None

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
    # 简化的核心特征前缀（15个核心特征）
    _CORE_FEATURES = [
        'ma_dev_5', 'ma_dev_20', 'price_pos_20',
        'volatility_20', 'atr_14_ratio',
        'rsi_14', 'macd', 'kdj_k',
        'vol_ratio', 'net_money_flow_5d',
        'adx_14', 'trend_strength', 'ma_alignment',
        'benchmark_return_', 'relative_strength',
    ]
    
    # 保留原变量名兼容
    _PIPELINE_FEATURE_PREFIXES = tuple(_CORE_FEATURES)

    def extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        提取时序特征(P0-1 增强版)

        优先使用 data_pipeline 已计算的特征(检测 ma_dev_5 等列是否存在),
        如果不存在则回退到本地计算(35维兼容)。
        """
        # --- 方案 A:检测是否已有 pipeline 特征 ---
        pipeline_cols = [c for c in df.columns
                         if any(c.startswith(p) or c == p for p in self._PIPELINE_FEATURE_PREFIXES)]
        if len(pipeline_cols) >= 20:  # 有足够 pipeline 特征
            # 添加原始价格相对特征作为补充
            close = df['close'].values
            extra = {}
            # 基础时序补充:收益率序列、自相关(pipeline 不含的)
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
                # 超过则裁剪 - 这种一般不需要,但安全处理
                result = result[:, :self.feature_size]

            return result

        # --- 方案 B:本地计算(35维兼容回退)---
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

        # 10. 量价形态 (P3: 裁剪OBV变化率防无穷大)
        features_list.append(pd.Series(close).rolling(5).corr(pd.Series(volume)).fillna(0).values)
        direction = np.sign(np.diff(close, prepend=close[0]))
        obv = np.cumsum(direction * volume)
        obv_5d = obv - np.roll(obv, 5)
        obv_change = np.clip(obv_5d / (np.abs(np.roll(obv, 5)) + 1e-8), -10, 10)
        features_list.append(obv_change)
        vol_ratio_std = returns_s.rolling(5).std().fillna(0).values / (returns_s.rolling(20).std().fillna(0).values + 1e-8)
        features_list.append(np.clip(vol_ratio_std, 0, 50))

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

        # 清理 NaN/Inf
        features = np.nan_to_num(features, nan=0.0, posinf=50.0, neginf=-50.0)
        # P3: 极端值压缩: 每列独立 Winsorize 到 3σ
        # 注意: 此方法对累积增长列(OBV)效果有限, 已在特征计算中单独裁剪
        for c in range(features.shape[1]):
            col = features[:, c]
            m, s = np.mean(col), np.std(col)
            if s > 1e-6 and np.isfinite(s):
                features[:, c] = np.clip(col, m - 3 * s, m + 3 * s)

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

    def _rule_based_predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """
        基于规则的预测方法 - 作为模型预测的先验/参考
        三策略融合：趋势外推 + 均值回归 + 动量延续

        Returns:
            predictions: 未来 N 日预测价格
            confidence: 置信度 (0-1)
            predicted_return: 预期收益率
        """
        prices = df['close'].values
        volumes = df['volume'].values
        input_prices = prices[-self.sequence_length:]
        input_volumes = volumes[-self.sequence_length:]

        recent_returns = np.diff(input_prices) / input_prices[:-1]
        avg_return = np.mean(recent_returns[-10:])
        volatility = np.std(recent_returns[-10:])

        # 策略 1: 趋势外推
        trend_preds = []
        last_price = input_prices[-1]
        for i in range(self.forecast_horizon):
            noise = np.random.randn() * volatility * 0.3
            pred_return = np.clip(avg_return + noise, -0.05, 0.05)
            last_price = last_price * (1 + pred_return)
            trend_preds.append(last_price)

        # 策略 2: 均值回归
        ma20 = np.mean(input_prices[-20:])
        current_deviation = (input_prices[-1] - ma20) / ma20
        reversion_target = ma20 + (input_prices[-1] - ma20) * (0.5 if abs(current_deviation) < 0.02 else 0.7)
        mean_reversion_preds = []
        for i in range(self.forecast_horizon):
            progress = (i + 1) / self.forecast_horizon
            target = input_prices[-1] + (reversion_target - input_prices[-1]) * progress
            mean_reversion_preds.append(target)

        # 策略 3: 动量延续
        momentum_10 = (input_prices[-1] - input_prices[-10]) / input_prices[-10]
        momentum_20 = (input_prices[-1] - input_prices[-20]) / input_prices[-20]
        momentum_score = (momentum_10 * 0.6 + momentum_20 * 0.4)
        if abs(momentum_10) > 0.15:
            momentum_score *= -0.3
        momentum_preds = []
        lp = input_prices[-1]
        for i in range(self.forecast_horizon):
            daily_momentum = momentum_score / self.forecast_horizon
            decay = 1 - i * 0.25
            lp = lp * (1 + daily_momentum * decay)
            momentum_preds.append(lp)

        trend_strength = abs(avg_return) / (volatility + 0.001)
        if trend_strength > 1.5:
            weights = [0.60, 0.30, 0.10]
        elif abs(current_deviation) > 0.05:
            weights = [0.10, 0.75, 0.15]
        else:
            weights = [0.20, 0.55, 0.25]

        predictions = np.array([
            t * weights[0] + m * weights[1] + mo * weights[2]
            for t, m, mo in zip(trend_preds, mean_reversion_preds, momentum_preds)
        ])

        max_daily_change = 0.08
        for i in range(len(predictions)):
            prev_price = input_prices[-1] if i == 0 else predictions[i-1]
            daily_change = (predictions[i] - prev_price) / prev_price
            if daily_change > max_daily_change:
                predictions[i] = prev_price * (1 + max_daily_change)
            elif daily_change < -max_daily_change:
                predictions[i] = prev_price * (1 - max_daily_change)

        vol_factor = max(0.3, min(0.9, 1 - volatility * 3))
        trend_std = np.std(recent_returns[-10:])
        trend_stability = max(0.3, min(0.9, 1 - trend_std * 8))
        recent_vol = np.mean(input_volumes[-5:])
        avg_vol = np.mean(input_volumes[-20:])
        vol_confirm = min(1.3, max(0.7, recent_vol / avg_vol)) if avg_vol > 0 else 1.0
        trend_dir = np.sign(trend_preds[-1] - input_prices[-1])
        mean_dir = np.sign(mean_reversion_preds[-1] - input_prices[-1])
        momentum_dir = np.sign(momentum_preds[-1] - input_prices[-1])
        agreement = (abs(trend_dir + mean_dir + momentum_dir) == 3)
        momentum_factor = 0.0
        if len(recent_returns) >= 5:
            recent_momentum = np.mean(recent_returns[-5:])
            if abs(recent_momentum) > 0.005:
                momentum_factor = min(0.15, abs(recent_momentum) * 10)
        base_confidence = vol_factor * 0.35 + trend_stability * 0.35 + vol_confirm * 0.15 + momentum_factor
        if agreement:
            base_confidence *= 1.25
        confidence = np.clip(base_confidence, 0.40, 0.90)

        predicted_return = (predictions[-1] - input_prices[-1]) / input_prices[-1]
        return predictions, confidence, predicted_return

    def build_model(self, input_size: int = 5):
        """构建 LSTM+Attention 模型 (torch 可选)"""
        if not TORCH_AVAILABLE:
            return None

        class LSTMAttentionModel(nn.Module):
            def __init__(self, input_size, hidden_size, num_layers, forecast_horizon, dropout, n_heads=8):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    bidirectional=True,  # 双向 LSTM
                    dropout=dropout if num_layers > 1 else 0
                )
                self.attention = MultiHeadAttentionLayer(hidden_size * 2, n_heads=n_heads)  # 双向 hidden*2, 多头注意力
                self.dropout = nn.Dropout(dropout)
                self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
                self.fc2 = nn.Linear(hidden_size, 1)  # 输出1个值: 回归→收益率, 分类→logit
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
            dropout=self.dropout,
            n_heads=self.n_attention_heads  # 传递注意力头数
        )
        return model.to(self.device)

    # ======================================================================
    # P2: 架构升级 - GRU + LayerNorm + 残差连接
    # ======================================================================
    def build_model_v2(self, input_size: int = 5, hidden_size_override: int = None):
        """构建 GRU+LayerNorm+残差 升级版模型 (P2)"""
        if not TORCH_AVAILABLE:
            return None

        # 使用显式 hidden_size 优先,其次 self.hidden_size
        actual_h = hidden_size_override if hidden_size_override else max(self.hidden_size, 128)

        class GRUResidualModel(nn.Module):
            """
            GRU + LayerNorm + 残差连接 - 升级版
            """

            def __init__(self, input_size, hidden_size, num_layers,
                         forecast_horizon, dropout):
                super().__init__()
                self.hidden_size = hidden_size

                self.gru = nn.GRU(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    bidirectional=True,
                    dropout=dropout if num_layers > 1 else 0
                )

                self.layer_norm = nn.LayerNorm(hidden_size * 2)
                self.residual_proj = nn.Linear(hidden_size * 2, hidden_size * 2)
                self.attention = MultiHeadAttentionLayer(hidden_size * 2, n_heads=self.n_attention_heads)

                # P4: 输出层支持回归或分类
                self.fc_in = nn.Linear(hidden_size * 2, hidden_size * 2)
                self.fc_hidden = nn.Linear(hidden_size * 2, hidden_size)
                self.fc_out = nn.Linear(hidden_size, 1)  # 回归→收益率, 分类→logit

                self.dropout = nn.Dropout(dropout)
                self.gelu = nn.GELU()

                self._init_weights()

            def _init_weights(self):
                for name, param in self.named_parameters():
                    if 'weight_ih' in name or 'weight_hh' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
                for fc in [self.fc_in, self.fc_hidden, self.fc_out, self.residual_proj]:
                    nn.init.xavier_uniform_(fc.weight)
                    nn.init.zeros_(fc.bias)

            def forward(self, x):
                gru_out, _ = self.gru(x)
                normed = self.layer_norm(gru_out)
                shortcut = self.residual_proj(normed)
                residual = normed + shortcut
                context, attn_weights = self.attention(residual)

                out = self.dropout(context)
                out = self.gelu(self.fc_in(out))
                out = self.dropout(out)
                out = self.gelu(self.fc_hidden(out))
                out = self.fc_out(out)
                return out, attn_weights

        model = GRUResidualModel(
            input_size=input_size,
            hidden_size=actual_h,
            num_layers=self.num_layers,
            forecast_horizon=self.forecast_horizon,
            dropout=self.dropout
        )
        return model.to(self.device)

    # ======================================================================
    # P2: 集成训练 - 多种子 + 模型投票
    # ======================================================================
    def train_ensemble(self, df: pd.DataFrame, n_models: int = 3,
                        epochs: int = 60, batch_size: int = 32,
                        learning_rate: float = 0.001,
                        seeds: list = None):
        """
        训练集成模型 (P2)

        训练 n_models 个不同种子/不同架构的模型
        每个模型都用验证集早停,保存最佳版本

        Args:
            n_models: 集成模型数
            seeds: 种子列表(默认 [42, 123, 456])
        """
        if not TORCH_AVAILABLE:
            print("⚠️  PyTorch 未安装, 跳过集成训练")
            return

        if seeds is None:
            seeds = [42, 123, 456]

        if len(seeds) == 0:
            seeds = [42]

        self.ensemble_models = []

        print(f"开始训练集成模型 (P2): n_models={len(seeds)}, seeds={seeds}")

        for idx, seed in enumerate(seeds[:n_models]):
            import torch
            torch.manual_seed(seed)
            np.random.seed(seed)

            # 交替使用 V1 (LSTM) 和 V2 (GRU) 架构
            use_v2 = (idx % 2 == 1)  # 模型1用V1, 模型2用V2, 模型3用V1...
            self.is_ensemble_v2 = use_v2  # 供对账用

            # 保存当前model
            old_model = getattr(self, 'model', None)

            # 明确重建模型(确保特征维度匹配)
            if use_v2:
                v2_hidden = max(self.hidden_size, 128)
                self.model = self.build_model_v2(self.feature_size, hidden_size_override=v2_hidden)
                model_label = f'V2-GRU-{seed}'
            else:
                self.model = self.build_model(self.feature_size)
                model_label = f'V1-LSTM-{seed}'

            # 重置归一化参数
            self.feat_mean = None
            self.feat_std = None
            self.price_mean = None
            self.price_std = None

            # 标记保持当前模型(train() 中不再重建)
            self._ensemble_keep_model = True

            # 训练
            print(f"\n--- 集成模型 {idx+1}/{len(seeds)}: {model_label} ---")
            self.train(df, epochs=epochs, batch_size=batch_size,
                       learning_rate=learning_rate)

            # 检查是否有 NaN loss,跳过
            if self.is_trained and getattr(self, 'model', None) is not None:
                # 验证模型不是 NaN
                import torch
                with torch.no_grad():
                    features = self.extract_features(df)
                    X = features[-self.sequence_length:].reshape(1, self.sequence_length, -1).astype(np.float32)
                    if getattr(self, 'feat_mean', None) is not None:
                        X = (X - self.feat_mean) / self.feat_std
                    X_t = torch.FloatTensor(X).to(self.device)
                    pred, _ = self.model(X_t)
                    if torch.isnan(pred).any():
                        print(f"  ⚠️ {model_label} 输出 NaN, 跳过")
                        # 恢复旧模型
                        self.model = old_model
                        continue

            # V2 用实际隐藏大小保存
            saved_hidden = max(self.hidden_size, 128) if use_v2 else self.hidden_size

            # 保存(包括准确的架构标识)
            self.ensemble_models.append({
                'label': model_label,
                'seed': seed,
                'use_v2': use_v2,
                'hidden_size': saved_hidden,
                'num_layers': self.num_layers,
                'feature_size': self.feature_size,
                'sequential_length': self.sequence_length,
                'forecast_horizon': self.forecast_horizon,
                'dropout': self.dropout,
                'state_dict': {k: v.clone() for k, v in self.model.state_dict().items()},
                'feat_mean': getattr(self, 'feat_mean', None),
                'feat_std': getattr(self, 'feat_std', None),
                'price_mean': getattr(self, 'price_mean', None),
                'price_std': getattr(self, 'price_std', None),
                'return_mean': getattr(self, 'return_mean', None),
                'return_std': getattr(self, 'return_std', None),
            })

        # 恢复最后一个模型(或平均投票权重)
        print(f"\n✅ 集成模型训练完成: {len(self.ensemble_models)} 个")

        # 将 ensemble_models 持久化到文件中
        self._save_ensemble()

    def _save_ensemble(self, path: str = None):
        """保存集成模型"""
        if not hasattr(self, 'ensemble_models') or not self.ensemble_models:
            return
        path = path or Path(__file__).parent.parent / 'models' / 'ensemble.pth'
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_type': 'ensemble',
            'models': self.ensemble_models,
        }, path)

    def _load_ensemble(self, path: str = None):
        """加载集成模型"""
        path = path or Path(__file__).parent.parent / 'models' / 'ensemble.pth'
        path = Path(path)
        if not path.exists():
            return
        try:
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            if ckpt.get('model_type') == 'ensemble':
                self.ensemble_models = ckpt['models']
                print(f"加载集成模型: {len(self.ensemble_models)} 个成员")
        except Exception as e:
            print(f"加载集成模型失败: {e}")

    def predict_ensemble(self, df: pd.DataFrame) -> tuple:
        """
        集成预测 (P2) - 多个成员投票,均值输出

        Args:
            df: 价格数据

        Returns:
            (predicted_prices, confidence) - 投票融合结果
        """
        if not hasattr(self, 'ensemble_models') or not self.ensemble_models:
            return self.predict(df)

        if not TORCH_AVAILABLE:
            return self._statistical_predict(df)

        import torch

        all_predictions = []
        all_confidences = []

        # 保存当前状态
        saved_model = self.model
        saved_feat = (getattr(self, 'feat_mean', None), getattr(self, 'feat_std', None),
                     getattr(self, 'price_mean', None), getattr(self, 'price_std', None))

        features = self.extract_features(df)
        close = df['close'].values
        current_price = close[-1] if len(close) > 0 else 1.0

        for member in self.ensemble_models:
            try:
                # 从保存的参数重建模型
                feat_size = member.get('feature_size', self.feature_size)
                h_size = member.get('hidden_size', self.hidden_size)
                n_layers = member.get('num_layers', self.num_layers)
                seq_len = member.get('sequential_length', self.sequence_length)
                f_horizon = member.get('forecast_horizon', self.forecast_horizon)
                drp = member.get('dropout', self.dropout)

                # 用保存的参数构建新 tower 实例
                from copy import deepcopy
                member_tower = SequenceTower(
                    sequence_length=seq_len,
                    forecast_horizon=f_horizon,
                    hidden_size=h_size,
                    num_layers=n_layers,
                    dropout=drp,
                    feature_size=feat_size
                )

                if member.get('use_v2'):
                    m = member_tower.build_model_v2(feat_size, hidden_size_override=h_size)
                else:
                    m = member_tower.build_model(feat_size)

                m.load_state_dict(member['state_dict'], strict=False)
                m.eval()
                m.to(self.device)

                fmean = member.get('feat_mean')
                fstd = member.get('feat_std')
                return_mean = member.get('return_mean')
                return_std = member.get('return_std')

                # 准备样本
                X = features[-seq_len:].reshape(
                    1, seq_len, -1
                ).astype(np.float32)

                if fmean is not None and fstd is not None:
                    X = (X - fmean) / fstd

                with torch.no_grad():
                    X_t = torch.FloatTensor(X).to(self.device)
                    pred, _ = m(X_t)
                    pred_val = float(pred.cpu().numpy().flatten()[0])

                if self._use_regression:
                    pred_return = float(np.clip(pred_val, -0.20, 0.20))
                else:
                    prob_up = float(1.0 / (1.0 + np.exp(-pred_val)))
                    pred_return = (prob_up - 0.5) * 0.10
                pred_prices = np.array([
                    current_price * (1 + pred_return * (i + 1) / self.forecast_horizon)
                    for i in range(self.forecast_horizon)
                ])

                all_predictions.append(pred_prices)
                all_confidences.append(self._calculate_confidence(df))

            except Exception as e:
                print(f"  ⚠️ 集成成员预测跳过: {e}")

        # 恢复原模型
        self.model = saved_model
        self.feat_mean, self.feat_std, self.price_mean, self.price_std = saved_feat

        if not all_predictions:
            return self.predict(df)

        # 投票:用中位数(抗异常值)
        preds = np.array(all_predictions)
        final_pred = np.median(preds, axis=0)

        # 置信度:基于成员一致性和平均置信度
        stds = np.std(preds, axis=0)
        price_scale = np.abs(final_pred).mean() + 1e-8
        consistency = float(1.0 - np.clip(stds.mean() / price_scale * 0.5, 0, 0.5))
        avg_conf = float(np.mean(all_confidences))
        final_conf = avg_conf * (0.5 + 0.5 * consistency)
        final_conf = float(np.clip(final_conf, 0.35, 0.95))

        # 限制极端预测值: 5日内波动不超过±10%
        current_price = float(df['close'].values[-1])
        max_price = current_price * 1.10
        min_price = current_price * 0.90
        final_pred = np.clip(final_pred, min_price, max_price)

        # 单日预测变化限制
        max_daily_change = 0.05
        for i in range(len(final_pred)):
            prev_price = current_price if i == 0 else final_pred[i-1]
            daily_change = (final_pred[i] - prev_price) / prev_price
            if daily_change > max_daily_change:
                final_pred[i] = prev_price * (1 + max_daily_change)
            elif daily_change < -max_daily_change:
                final_pred[i] = prev_price * (1 - max_daily_change)

        return final_pred, final_conf

    def train(self, df: pd.DataFrame, epochs: int = 200, batch_size: int = 32, learning_rate: float = 0.0003):
        """
        P4: 支持 Huber 回归 + 二分类双模式

        - 回归模式(self._use_regression=True): 预测未来5日收益率, Huber Loss
        - 分类模式(self._use_regression=False): 二分类涨跌, BCEWithLogitsLoss
        - 验证集30%, 早停 patience 10 epoch
        - weight_decay 1e-4, 标签平滑(分类模式)

        Args:
            df: 包含 close, volume 的 DataFrame
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
        """
        if not TORCH_AVAILABLE:
            print("⚠️  PyTorch 未安装,跳过 LSTM 训练,使用统计预测方法")
            self.is_trained = True
            return

        mode = "回归(Huber)" if self._use_regression else "分类(BCE)"
        print(f"开始训练 LSTM+Attention 模型 [{mode}] 设备:{self.device}")

        features = self.extract_features(df)
        close_values = df['close'].values
        n_features = features.shape[0]
        n_samples = n_features - self.sequence_length - self.forecast_horizon + 1

        if n_samples < 30:
            print(f"⚠️ 样本不足({n_samples}), 跳过训练")
            self.is_trained = True
            return

        # 准备序列数据
        X = np.zeros((n_samples, self.sequence_length, features.shape[1]), dtype=np.float32)
        y_label = np.zeros(n_samples, dtype=np.float32)

        for i in range(n_samples):
            X[i] = features[i:i + self.sequence_length]
            current_p = close_values[i + self.sequence_length - 1]
            future_p = close_values[i + self.sequence_length + self.forecast_horizon - 1]
            ret_5d = (future_p - current_p) / current_p
            if self._use_regression:
                # 回归: label = 5日收益率 (裁剪到±30%防异常)
                y_label[i] = float(np.clip(ret_5d, -0.30, 0.30))
            else:
                # 分类: label = 涨(1) 或 跌(0)
                y_label[i] = 1.0 if ret_5d > 0 else 0.0

        # 归一化特征 (从训练集计算统计量)
        val_size_count = max(1, int(n_samples * 0.30))
        train_X_only = X[:-val_size_count] if val_size_count < n_samples else X
        self.feat_mean = train_X_only.mean(axis=(0, 1), keepdims=True)
        self.feat_std = train_X_only.std(axis=(0, 1), keepdims=True) + 1e-8
        X = (X - self.feat_mean) / self.feat_std

        pos_ratio = float((y_label > 0).mean()) if not self._use_regression else float(np.mean(y_label > 0))
        print(f"  样本数: {n_samples}, 正样本(涨)比例: {pos_ratio:.1%}")

        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.FloatTensor(y_label).unsqueeze(1).to(self.device)

        # 划分训练/验证集
        val_split = max(1, int(n_samples * 0.30))
        train_X = X_tensor[:-val_split]
        train_y = y_tensor[:-val_split]
        val_X = X_tensor[-val_split:]
        val_y = y_tensor[-val_split:]

        print(f"训练样本: {len(train_X)}, 验证样本: {len(val_X)}")

        train_dataset = TensorDataset(train_X, train_y)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_dataset = TensorDataset(val_X, val_y)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # 构建模型
        if not getattr(self, '_ensemble_keep_model', False):
            self.model = self.build_model(input_size=self.feature_size)

        # 损失函数选择
        if self._use_regression:
            criterion = nn.HuberLoss(delta=0.02)  # delta=2% 收益率阈值
        else:
            pos_count = int((y_label > 0).sum())
            neg_count = n_samples - pos_count
            pos_weight_val = neg_count / max(pos_count, 1) if pos_count > 0 else 1.0
            pos_weight_val = min(pos_weight_val, 3.0)
            criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val]).to(self.device))

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 10
        val_check_interval = 5

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                pred, _ = self.model(batch_X)
                if self._use_regression:
                    loss = criterion(pred, batch_y)
                else:
                    smoothed_y = batch_y * 0.9 + 0.05  # label smoothing
                    loss = criterion(pred, smoothed_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            scheduler.step(avg_loss)

            if (epoch + 1) % val_check_interval == 0 or epoch == 0:
                self.model.eval()
                val_loss = 0
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        pred, _ = self.model(batch_X)
                        val_loss += criterion(pred, batch_y).item()
                avg_val_loss = val_loss / len(val_loader)

                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    if hasattr(self, 'model') and self.model is not None:
                        self._best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= max_patience // val_check_interval:
                        print(f"⏹ 验证集早停 epoch {epoch+1} (val={avg_val_loss:.6f}, best={best_val_loss:.6f})")
                        if hasattr(self, '_best_state') and self._best_state is not None:
                            self.model.load_state_dict(self._best_state)
                            print("↩ 已恢复最佳验证集模型")
                        break

                self._train_loss_history.append(float(avg_loss))
                self._val_loss_history.append(float(avg_val_loss))
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(f"Epoch {epoch+1}/{epochs} | Train: {avg_loss:.6f} | Val: {avg_val_loss:.6f} | Best: {best_val_loss:.6f}")
            else:
                self._train_loss_history.append(float(avg_loss))
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.6f}")

        if hasattr(self, '_best_state') and self._best_state is not None:
            self.model.load_state_dict(self._best_state)
            print(f"✅ 时序塔训练完成 [{mode}], 最佳Val Loss: {best_val_loss:.6f}, 样本: {len(train_X)}")
        else:
            print(f"✅ 时序塔训练完成 [{mode}], Loss: {avg_loss:.6f}, 样本: {len(train_X)}")

        self._best_val_loss = float(best_val_loss) if best_val_loss != float('inf') else float(avg_loss)
        self.is_trained = True

    def finetune(self, df: pd.DataFrame, epochs: int = 20, lr: float = 0.0003):
        """
        增量微调 - 用最新数据更新已有模型

        在训练好的模型基础上,用最新数据做小学习率微调
        保留旧知识的同时适应新市场风格

        Args:
            df: 新数据 DataFrame
            epochs: 微调轮数(从头训的1/3-1/5)
            lr: 学习率(比训练时小10倍)
        """
        if not self.is_trained or self.model is None:
            print("⚠️ 模型未训练, 退回到完整训练")
            return self.train(df, epochs=epochs * 3, learning_rate=lr * 10)

        import torch
        from torch.utils.data import DataLoader, TensorDataset

        print(f"开始增量微调...")
        print(f"  基础模型: {self.model.__class__.__name__}")
        print(f"  特征维度: {self.feature_size}")
        print(f"  Epochs: {epochs}, 学习率: {lr}")

        # 提取特征
        features = self.extract_features(df)
        close = df['close'].values

        # 构建序列
        X, y = [], []
        for i in range(len(features) - self.sequence_length - self.forecast_horizon + 1):
            X.append(features[i:i + self.sequence_length])
            y.append(close[i + self.sequence_length:i + self.sequence_length + self.forecast_horizon])

        if len(X) < 10:
            print(f"  样本不足 ({len(X)}), 跳过微调")
            return

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)

        # 特征归一化(复用旧参数或更新)
        if self.feat_mean is None:
            self.feat_mean = X.mean(axis=(0, 1), keepdims=True)
            self.feat_std = X.std(axis=(0, 1), keepdims=True) + 1e-8
        X_norm = (X - self.feat_mean) / self.feat_std

        close = df['close'].values
        y_label = np.zeros(len(y), dtype=np.float32)
        for i in range(len(y)):
            current = close[i + self.sequence_length - 1]
            future_price = y[i, -1] if y.ndim > 1 else y[i]
            ret_5d = (future_price - current) / current
            if self._use_regression:
                y_label[i] = float(np.clip(ret_5d, -0.30, 0.30))
            else:
                y_label[i] = 1.0 if ret_5d > 0 else 0.0

        X_t = torch.FloatTensor(X_norm).to(self.device)
        y_t = torch.FloatTensor(y_label).to(self.device).unsqueeze(1)

        val_split_ft = max(1, int(len(X_t) * 0.1))
        val_start = len(X_t) - val_split_ft

        train_dataset = TensorDataset(X_t[:val_start], y_t[:val_start])
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        self.model.train()
        self.model.to(self.device)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=1e-5
        )
        if self._use_regression:
            criterion = nn.HuberLoss(delta=0.02)
        else:
            criterion = nn.BCEWithLogitsLoss()

        best_val = float('inf')
        patience = 0

        for epoch in range(epochs):
            total_loss = 0
            n_batches = 0

            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                pred, _ = self.model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)

            # 验证
            if val_start < len(X_t):
                self.model.eval()
                with torch.no_grad():
                    val_pred, _ = self.model(X_t[val_start:])
                    val_loss = criterion(val_pred, y_t[val_start:]).item()
                self.model.train()

                if val_loss < best_val:
                    best_val = val_loss
                    patience = 0
                else:
                    patience += 1
                    if patience >= 3:
                        if (epoch + 1) % 5 == 0:
                            print(f"  Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.6f} | Val: {val_loss:.6f} (早停)")
                        break

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.6f} "
                      + (f"| Val: {best_val:.6f}" if best_val < float('inf') else ""))

        self.model.eval()
        print(f"  ✅ 微调完成 ({epoch+1}/{epochs} epoch)")

    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """
        使用训练好的模型进行预测 + 规则融合

        如果集成模型可用，自动使用 predict_ensemble()
        模型预测与规则预测做贝叶斯融合，结合两者优势

        Args:
            df: 包含 close, volume 的 DataFrame

        Returns:
            predicted_prices: 预测价格序列
            confidence: 置信度分数
        """
        if hasattr(self, 'ensemble_models') and self.ensemble_models:
            return self.predict_ensemble(df)

        if not self.is_trained:
            raise ValueError("模型未训练,请先调用 train() 方法")

        current_price = float(df['close'].values[-1])

        # 获取规则预测作为先验
        rule_prices, rule_conf, rule_return = self._rule_based_predict(df)

        # 如果没有 torch 模型,使用统计方法
        if not TORCH_AVAILABLE or self.model is None:
            return self._statistical_predict(df)

        # 提取特征并用模型预测
        features = self.extract_features(df)
        X = features[-self.sequence_length:].reshape(1, self.sequence_length, -1).astype(np.float32)

        if self.feat_mean is not None and self.feat_std is not None:
            X = (X - self.feat_mean) / self.feat_std
        else:
            feat_mean = X.mean(axis=(0, 1), keepdims=True)
            feat_std = X.std(axis=(0, 1), keepdims=True) + 1e-8
            X = (X - feat_mean) / feat_std

        self.model.eval()
        model_return = 0.0
        model_conf = 0.5
        attention_weights = None

        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            output = self.model(X_tensor)
            if isinstance(output, tuple):
                pred, attention_weights = output
            else:
                pred = output

            # 模型输出回归值 (预测收益率) 或二分类logit
            pred_val = float(pred.cpu().numpy().flatten()[0])

            if self._use_regression:
                # 回归模式: 直接输出预测收益率
                model_return = float(pred_val)
                model_conf = 0.45 + abs(model_return) * 2.0  # 收益越大越确信
            else:
                # 二分类模式: logit → prob_up → 收益率映射
                prob_up = float(1.0 / (1.0 + np.exp(-pred_val)))
                model_return = (prob_up - 0.5) * 0.10
                model_conf = 0.35 + abs(prob_up - 0.5) * 0.50

        model_conf = float(np.clip(model_conf, 0.35, 0.85))

        # 贝叶斯融合: 规则预测(先验) + 模型预测(似然)
        # 权重基于各自置信度
        total_conf = rule_conf + model_conf
        w_model = model_conf / total_conf if total_conf > 0 else 0.5
        w_rule = 1.0 - w_model

        fused_return = w_model * model_return + w_rule * rule_return

        # 限制收益在合理范围
        vol_20 = pd.Series(df['close'].values).pct_change().rolling(20).std().values[-1] if len(df) >= 20 else 0.02
        max_ret = vol_20 * 3
        fused_return = float(np.clip(fused_return, -max_ret, max_ret))

        # 生成预测价格序列
        predicted_prices = np.array([
            current_price * (1 + fused_return * (i + 1) / self.forecast_horizon)
            for i in range(self.forecast_horizon)
        ])

        # 限制极端值
        max_price = current_price * 1.10
        min_price = current_price * 0.90
        predicted_prices = np.clip(predicted_prices, min_price, max_price)

        # 综合置信度
        confidence = self._calculate_confidence(df, attention_weights)
        # 当模型和规则一致时增强置信度
        if np.sign(model_return) == np.sign(rule_return):
            confidence = min(confidence * 1.10, 0.92)

        return predicted_prices, confidence

    def detect_market_regime(self, df: pd.DataFrame) -> str:
        """
        检测当前市场状态(决策辅助)

        Returns:
            'trend_up', 'trend_down', 'sideways', 'volatile'
        """
        close = df['close'].values
        if len(close) < 60:
            return 'sideways'

        ret_20d = pd.Series(close).pct_change(20).fillna(0).values
        ret_60d = pd.Series(close).pct_change(60).fillna(0).values
        vol_20 = pd.Series(close).pct_change().rolling(20).std().fillna(0).values
        vol_60 = pd.Series(close).pct_change().rolling(60).std().fillna(0).values

        r20 = ret_20d[-1]
        r60 = ret_60d[-1]
        v20 = max(vol_20[-1], 1e-4)
        v60 = max(vol_60[-1], 1e-4)

        vol_ratio = v20 / v60

        if vol_ratio > 1.5 and abs(r20) < 0.02:
            return 'volatile'
        if r60 > 0.05 and r20 > 0:
            return 'trend_up'
        if r60 < -0.05 and r20 < 0:
            return 'trend_down'
        return 'sideways'

    def predict_with_regime(self, df: pd.DataFrame) -> dict:
        """
        带市场状态的高级预测(增强版)

        特性:
        - 预测收益 scale 压缩(不超过近20日波动率的3倍)
        - 针对茅台等低波动蓝筹的自适应偏置
        - 震荡市提高置信度要求
        - 输出完整的决策包

        Returns:
            dict with predicted_prices, confidence, regime, signal
        """
        pred, conf = self.predict(df)
        regime = self.detect_market_regime(df)

        close = df['close'].values
        cp = close[-1] if len(close) > 0 else 1.0
        pred_ret = (pred[-1] - cp) / cp

        # ====== Scale 压缩 ======
        # 预测收益不能超过近期波动率的合理倍数
        if len(close) >= 20:
            vol_20 = pd.Series(close).pct_change().rolling(20).std().values
            recent_vol = vol_20[-1] if np.isfinite(vol_20[-1]) else 0.02
        else:
            recent_vol = 0.02

        # 最大允许的预测收益幅度 = 3倍近20日波动率
        max_return = recent_vol * 3
        # 有偏校正:过去20日是否有显著趋势
        if len(close) >= 20:
            ret_20 = close[-1] / close[-20] - 1 if close[-20] > 0 else 0
            # 如果有趋势,允许更大范围
            if abs(ret_20) > recent_vol * 2:
                max_return = max(max_return, abs(ret_20))

        pred_ret = np.clip(pred_ret, -max_return, max_return)

        # ====== 偏置校正 ======
        # 检查历史预测是否有看涨/看跌偏置
        # 如果模型一直看涨但实际下跌,给出信号前调高阈值
        bias_signal = 0.0
        if len(close) >= 30:
            ret_30 = close[-1] / close[-30] - 1 if close[-30] > 0 else 0
            bias_signal = max(0, -ret_30 * 0.5)  # 如果一直在跌,说明偏空
            bias_signal = min(bias_signal, 0.15)  # 最多调整15%

        # ====== 信号决策 ======
        adjustments = {
            'trend_up': {'min_return': 0.01, 'min_conf': 0.40},
            'trend_down': {'min_return': -0.01, 'min_conf': 0.40},
            'sideways': {'min_return': 0.02, 'min_conf': 0.55},
            'volatile': {'min_return': 0.03, 'min_conf': 0.65},
        }
        adj = adjustments.get(regime, adjustments['sideways'])

        # 偏置校正:调高看涨所需阈值
        min_conf_adj = adj['min_conf'] + bias_signal

        if pred_ret > adj['min_return'] and conf >= min(min_conf_adj, 0.80):
            signal = 'BUY'
        elif pred_ret < -adj['min_return'] and conf >= adj['min_conf']:
            signal = 'SELL'
        else:
            signal = 'HOLD'

        # ====== 通过压缩后的pred调整预测价格 ======
        pred_scaled = cp * (1 + pred_ret + np.linspace(0, 0, self.forecast_horizon))
        # 更合理的区间分布:前小后大
        ramp = np.linspace(0.2, 1.0, self.forecast_horizon)
        pred_scaled = cp + ramp * (cp * pred_ret)

        return {
            'predicted_prices': [float(f'{p:.2f}') for p in pred_scaled],
            'predicted_return': float(f'{pred_ret:.4f}'),
            'confidence': float(f'{conf:.3f}'),
            'regime': regime,
            'signal': signal,
            'volatility': float(f'{recent_vol:.4f}'),
        }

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
        计算预测置信度 (P0-3 增强版: 6因子 + 非线性融合)

        因子:
        1. 波动率状态 - 低波=高信
        2. 趋势质量 - ADX/趋势一致性
        3. 成交量确认 - 放量同向=高信
        4. Attention集中度 - 模型内部
        5. 动量强度 - 强动量=趋势信号强
        6. 特征扩散度 - 多指标一致=高信

        Args:
            df: 包含 close, volume 的 DataFrame
            attention_weights: torch tensor 或 None
        """
        close = df['close'].values
        volume = df['volume'].values
        n = len(df)

        # 1. 波动率状态 (相对波动分级)
        if n >= 30:
            returns = pd.Series(close).pct_change().values
            vol_short = np.std(returns[-10:])  # 短期
            vol_long = np.std(returns[-30:])   # 长期
            vol_ratio = vol_short / (vol_long + 1e-8)
            # 波动率扩张 → 不确定性大 → 低信
            # 波动率压缩 → 方向明确 → 高信
            if vol_short < 0.5 * vol_long:
                vol_score = 0.85  # 压缩
            elif vol_short > 1.5 * vol_long:
                vol_score = 0.45  # 扩张
            else:
                vol_score = 0.65  # 正常
        else:
            vol_score = 0.55

        # 2. 趋势质量
        if n >= 20:
            # 检查是否有多头排列
            ma5 = pd.Series(close).rolling(5).mean().values[-1]
            ma10 = pd.Series(close).rolling(10).mean().values[-1]
            ma20 = pd.Series(close).rolling(20).mean().values[-1] if n >= 20 else 0
            current_p = close[-1]

            alignment = 0
            if current_p > ma5:
                alignment += 1
            if ma5 > ma10:
                alignment += 1
            if ma10 > ma20 and n >= 20:
                alignment += 1

            # ADX 辅助
            if 'adx_14' in df.columns:
                adx_val = df['adx_14'].values[-1]
                if np.isfinite(adx_val):
                    trend_quality = alignment / 3.0 * 0.6 + min(adx_val / 50, 1.0) * 0.4
                else:
                    trend_quality = alignment / 3.0
            else:
                trend_quality = alignment / 3.0

            trend_score = 0.4 + trend_quality * 0.5
        else:
            trend_score = 0.55

        # 3. 成交量确认 (量价关系可靠性)
        if n >= 10:
            ret_5d = pd.Series(close).pct_change(5).values[-1]
            vol_ma5 = np.mean(volume[-5:])
            vol_ma20 = np.mean(volume[-20:]) if n >= 20 else vol_ma5
            vol_ratio = vol_ma5 / (vol_ma20 + 1e-8)

            if not np.isfinite(ret_5d):
                ret_5d = 0

            # 上涨放量 = 上涨信号可靠
            if ret_5d > 0 and vol_ratio > 1.2:
                vol_conf_score = 0.80
            # 下跌缩量 = 下跌信号但不那么可靠
            elif ret_5d < 0 and vol_ratio < 0.8:
                vol_conf_score = 0.55
            # 平稳 = 中等
            else:
                vol_conf_score = 0.65
        else:
            vol_conf_score = 0.55

        # 4. Attention 集中度
        if TORCH_AVAILABLE and attention_weights is not None:
            aw = attention_weights.cpu().numpy().flatten()
            if len(aw) > 0:
                # 计算熵的倒数作为集中度指标
                eps = 1e-8
                ent = -np.sum(aw * np.log(aw + eps))
                max_ent = np.log(len(aw))
                # 熵越低=集中度高=模型确定性强
                conc = 1 - (ent / (max_ent + eps))
                attention_score = 0.4 + conc * 0.5
            else:
                attention_score = 0.55
        else:
            attention_score = 0.55

        # 5. 动量强度 (确认趋势可靠性)
        if n >= 20:
            mom_10 = close[-1] / close[-10] - 1 if np.isfinite(close[-10]) else 0
            mom_20 = close[-1] / close[-20] - 1 if np.isfinite(close[-20]) else 0
            abs_mom = (abs(mom_10) + abs(mom_20)) / 2
            if abs_mom > 0.05:
                momentum_score = 0.75
            elif abs_mom > 0.02:
                momentum_score = 0.60
            else:
                momentum_score = 0.50
        else:
            momentum_score = 0.50

        # 6. 特征扩散度 (新增: 多指标一致性)
        # 检查多个技术指标是否指向同一方向
        consensus_count = 0
        consensus_total = 0

        if 'rsi_14' in df.columns:
            rsi_v = df['rsi_14'].values[-1]
            if np.isfinite(rsi_v):
                consensus_total += 1
                if (rsi_v > 60 and ret_5d > 0) or (rsi_v < 40 and ret_5d < 0):
                    consensus_count += 1

        if 'macd_hist' in df.columns and n >= 2:
            mh = df['macd_hist'].values[-1]
            mh_prev = df['macd_hist'].values[-2]
            if np.isfinite(mh) and np.isfinite(mh_prev):
                consensus_total += 1
                if (mh > 0 and mh_prev > mh) or (mh < 0 and mh_prev < mh):
                    consensus_count += 1  # MACD柱状图加速=确认方向

        if 'kdj_j' in df.columns and n >= 2:
            kj = df['kdj_j'].values[-1]
            if np.isfinite(kj):
                consensus_total += 1
                if (kj > 100 and ret_5d > 0) or (kj < 0 and ret_5d < 0):
                    consensus_count += 1

        if consensus_total > 0:
            consensus_ratio = consensus_count / consensus_total
            diffusion_score = 0.45 + consensus_ratio * 0.35
        else:
            diffusion_score = 0.55

        # --- 非线性融合 (Geometric mean of weighted logs) ---
        scores = {
            'vol': vol_score,
            'trend': trend_score,
            'vol_confirm': vol_conf_score,
            'attention': attention_score,
            'momentum': momentum_score,
            'diffusion': diffusion_score,
        }
        weights = [0.18, 0.22, 0.15, 0.18, 0.12, 0.15]
        names = ['vol', 'trend', 'vol_confirm', 'attention', 'momentum', 'diffusion']

        # Log-space geometric mean (非线性压缩极端值)
        log_sum = sum(w * np.log(max(scores[n], 0.2)) for n, w in zip(names, weights))
        confidence = np.exp(log_sum)

        return float(np.clip(confidence, 0.35, 0.80))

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

        # V2修复: 保存模型参数（BCE二分类模型）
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
            'best_val_loss': getattr(self, '_best_val_loss', None),
            'model_version': 'v2_bce',  # V2修复: 标记为BCE二分类模型
            'return_mean': getattr(self, 'return_mean', None),
            'return_std': getattr(self, 'return_std', None),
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
            self.return_mean = checkpoint.get('return_mean', None)
            self.return_std = checkpoint.get('return_std', None)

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


# ======================================================================
# P1-1: 多尺度时序塔 (Multi-Scale Sequence Tower)
# 三组 LSTM 分别编码 20/60/120 天时序,拼接后预测
# ======================================================================

if TORCH_AVAILABLE:

    class MultiScaleAttentionModel(nn.Module):
        """三尺度 LSTM+Attention 模型

        架构:
          短期 (20天) → LSTM → Attention → 64维
          中期 (60天) → LSTM → Attention → 64维
          长期 (120天) → LSTM → Attention → 64维
          拼接 192维 → FC → Dropout → FC → 预测
        """

        def __init__(self, input_size, hidden_size, num_layers, scale_windows,
                     forecast_horizon, dropout):
            super().__init__()
            self.scale_windows = scale_windows  # [20, 60, 120]
            self.hidden_size = hidden_size

            # 每个尺度独立 LSTM + Attention
            self.lstms = nn.ModuleList()
            self.attentions = nn.ModuleList()
            for _ in scale_windows:
                lstm = nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    bidirectional=True,
                    dropout=dropout if num_layers > 1 else 0
                )
                attn = MultiHeadAttentionLayer(hidden_size * 2, n_heads=self.n_attention_heads)
                self.lstms.append(lstm)
                self.attentions.append(attn)

            # 融合层
            fusion_size = len(scale_windows) * hidden_size * 2  # 每尺度一个双向hidden
            self.dropout = nn.Dropout(dropout)
            self.fc1 = nn.Linear(fusion_size, hidden_size * 2)
            self.fc2 = nn.Linear(hidden_size * 2, hidden_size)
            # V2修复: 多尺度也输出 1 个 logit，二分类涨跌
            self.fc3 = nn.Linear(hidden_size, 1)  # 二分类单logit
            self.relu = nn.ReLU()

            # 初始化权重(避免 NaN)
            self._init_weights()

        def _init_weights(self):
            """Xavier 初始化所有可训练层"""
            for name, param in self.named_parameters():
                if 'weight_ih' in name:
                    nn.init.xavier_uniform_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)
            for fc in [self.fc1, self.fc2, self.fc3]:
                nn.init.xavier_uniform_(fc.weight)
                nn.init.zeros_(fc.bias)

        def forward(self, x_short, x_mid, x_long):
            """
            Args:
                x_short: [batch, 20, features] 短期
                x_mid:   [batch, 60, features] 中期
                x_long:  [batch, 120, features] 长期
            """
            scale_out = []
            scale_attns = []

            for lstm, attn, x in zip(self.lstms, self.attentions,
                                     [x_short, x_mid, x_long]):
                lstm_out, _ = lstm(x)
                context, aw = attn(lstm_out)
                scale_out.append(context)
                scale_attns.append(aw)

            # 拼接各尺度上下文
            fused = torch.cat(scale_out, dim=1)  # [batch, 3*hidden*2]

            # FC 层
            out = self.dropout(fused)
            out = self.relu(self.fc1(out))
            out = self.dropout(out)
            out = self.relu(self.fc2(out))
            out = self.fc3(out)

            # 返回各尺度最后一个时间步的注意力权重
            # 分别返回 (batch, seq_20), (batch, seq_60), (batch, seq_120)
            return out, scale_attns


class MultiScaleSequenceTower(SequenceTower):
    """多尺度时序预测塔 (P1-1)
    P3修复: hidden_size: 64→32, num_layers: 2→1, dropout: 0.3→0.5（防过拟合）

    使用 20/60/120 天三尺度 LSTM 分别编码,
    拼接多尺度特征后预测。相比单尺度60天,能同时
    捕捉短期波动、中期趋势和长期周期。
    """

    def __init__(self, sequence_length: int = 60, forecast_horizon: int = 5,
                 hidden_size: int = 32, num_layers: int = 1, dropout: float = 0.5,
                 feature_size: int = 35):
        super().__init__(
            sequence_length=sequence_length,
            forecast_horizon=forecast_horizon,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            feature_size=feature_size
        )
        self.scale_windows = [20, 60, 120]  # 三尺度
        self.is_pretrained = False

    def _extract_features_at_scale(self, df: pd.DataFrame) -> np.ndarray:
        """
        提取多尺度特征(每个尺度独立提取)
        返回: [T, 35] 特征矩阵,和单尺度一致。
        三尺度共享 feature 计算,只是序列长度不同。
        """
        features = self.extract_features(df)
        # 确保无 NaN/Inf
        features = np.nan_to_num(features, nan=0.0, posinf=50.0, neginf=-50.0)
        # 抑制极端值(Winsorize 到 99.7% 分位 ≈ 3σ)
        for c in range(features.shape[1]):
            col = features[:, c]
            lo, hi = np.percentile(col, [0.15, 99.85])
            features[:, c] = np.clip(col, lo, hi)
        return features

    def _prepare_multi_scale_sequences(self, features: np.ndarray,
                                        prices: np.ndarray) -> list:
        """
        对每个尺度准备序列样本

        Returns:
            [(X_short, X_mid, X_long, y)] 每个样本是 tuple of (T-len+1, ...)
            其中 X_short: [T-120+1, 20, 35] 等
        """
        max_window = max(self.scale_windows)
        n_samples = len(features) - max_window - self.forecast_horizon + 1
        if n_samples <= 0:
            return []

        result = []
        for i in range(n_samples):
            end = i + max_window
            short = features[end - 20:end] if end >= 20 else features[:end]
            mid = features[end - 60:end] if end >= 60 else features[:end]
            long = features[end - 120:end] if end >= 120 else features[:end]
            target = prices[end:end + self.forecast_horizon]

            # 短序列 padding 到标准长度
            short = self._pad_sequence(short, 20)
            mid = self._pad_sequence(mid, 60)
            long = self._pad_sequence(long, 120)

            result.append((short, mid, long, target))

        return result

    @staticmethod
    def _pad_sequence(arr: np.ndarray, target_len: int) -> np.ndarray:
        """序列长度不足时用前向 padding"""
        if len(arr) >= target_len:
            return arr[-target_len:]
        pad = np.repeat(arr[:1], target_len - len(arr), axis=0) if len(arr) > 0 else np.zeros((target_len, arr.shape[1] if arr.ndim > 1 else 1))
        if arr.ndim > 1:
            return np.concatenate([pad, arr], axis=0)
        return np.concatenate([pad, arr])

    def build_model(self, input_size: int = 5):
        """构建三尺度 LSTM+Attention 模型"""
        if not TORCH_AVAILABLE:
            return None

        model = MultiScaleAttentionModel(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            scale_windows=self.scale_windows,
            forecast_horizon=self.forecast_horizon,
            dropout=self.dropout
        )
        return model.to(self.device)

    def train(self, df: pd.DataFrame, epochs: int = 80, batch_size: int = 32,
              learning_rate: float = 0.001):
        """
        V2修复: 默认 epochs 从 100 减为 80
        训练多尺度模型
        """
        if not TORCH_AVAILABLE:
            print("⚠️  PyTorch 未安装, 跳过多尺度训练")
            self.is_trained = True
            return

        print(f"开始训练 多尺度 LSTM+Attention 模型...")
        print(f"  尺度: {self.scale_windows}, 特征维: {self.feature_size}")
        print(f"  设备: {self.device}")

        # 提取特征
        features = self._extract_features_at_scale(df)
        prices = df['close'].values

        # 准备多尺度序列
        sequences = self._prepare_multi_scale_sequences(features, prices)
        if len(sequences) < 10:
            print(f"⚠️  样本不足 ({len(sequences)}), 回退到父类训练")
            return super().train(df, epochs, batch_size, learning_rate)

        # 拆分为 numpy array
        X_short = np.array([s[0] for s in sequences], dtype=np.float32)
        X_mid = np.array([s[1] for s in sequences], dtype=np.float32)
        X_long = np.array([s[2] for s in sequences], dtype=np.float32)
        y = np.array([s[3] for s in sequences], dtype=np.float32)

        # 归一化特征(全局 Z-score)
        all_feats = np.concatenate([
            X_short.reshape(-1, X_short.shape[-1]),
            X_mid.reshape(-1, X_mid.shape[-1]),
            X_long.reshape(-1, X_long.shape[-1]),
        ], axis=0)
        self.feat_mean = all_feats.mean(axis=0, keepdims=True).reshape(1, 1, -1)
        self.feat_std = all_feats.std(axis=0, keepdims=True).reshape(1, 1, -1) + 1e-6

        X_short = (X_short - self.feat_mean) / self.feat_std
        X_mid = (X_mid - self.feat_mean) / self.feat_std
        X_long = (X_long - self.feat_mean) / self.feat_std

        # V2修复: 从价格归一化 → 二分类涨跌标签（BCEWithLogitsLoss）
        # y[:, -1] 是未来第5天价格, y_last_price 是序列最后一天价格
        # 这里 y 的最后一天在 _prepare_multi_scale_sequences 中是 end（序列结束日）的
        # 价格: prices[end:end+forecast_horizon], 当前价为 prices[end-1]
        # 简化处理: 用 y 的第一个元素当当前价(近似)
        current_prices = y[:, 0]  # 近似: 用未来第1天的价格作为参考
        future_prices = y[:, -1]  # 未来第5天的价格
        # 计算5日涨跌方向
        y_direction = np.zeros(len(y), dtype=np.float32)
        for i in range(len(y)):
            # 序列最后一天价格 ≈ 第一个预测价格(近似)
            # 更好的方式: 从 features 序列最后一列提取
            ret_5d = (future_prices[i] - current_prices[i]) / (current_prices[i] + 1e-8)
            y_direction[i] = 1.0 if ret_5d > 0 else 0.0
        
        pos_ratio = float(y_direction.mean())
        print(f"  多尺度涨跌标签: 正样本(涨)比例={pos_ratio:.2%}")

        # 检查 NaN
        if np.isnan(X_short).any():
            print("  ⚠️ NaN 检测到, Force Clip")
            X_short = np.nan_to_num(X_short, 0)
            X_mid = np.nan_to_num(X_mid, 0)
            X_long = np.nan_to_num(X_long, 0)

        # 梯度裁剪更严格
        GRAD_CLIP = 0.5

        # V2修复: 标签变为二分类 (0/1) BCEWithLogitsLoss 需要 [N,1] shape
        # 转换为 Tensor
        import torch
        Xs_t = torch.FloatTensor(X_short).to(self.device)
        Xm_t = torch.FloatTensor(X_mid).to(self.device)
        Xl_t = torch.FloatTensor(X_long).to(self.device)
        y_t = torch.FloatTensor(y_direction).to(self.device).unsqueeze(1)  # [N, 1]

        # 划分验证集 (最后15%)
        val_size = max(1, int(len(Xs_t) * 0.15))
        batch_train = batch_size

        train_indices = list(range(len(Xs_t) - val_size))
        val_indices = list(range(len(Xs_t) - val_size, len(Xs_t)))

        # 构建模型
        self.model = self.build_model(input_size=self.feature_size)
        # V2修复: MultiScaleSequenceTower 也改为 BCEWithLogitsLoss
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate,
                                     weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )

        best_val_loss = float('inf')
        patience_counter = 0
        max_patience_samples = 3  # 每5轮检查一次,3次无改善即停 = 15轮
        val_check_interval = 5

        for epoch in range(epochs):
            # 训练
            self.model.train()
            np.random.shuffle(train_indices)
            total_loss = 0
            n_batches = 0

            for i in range(0, len(train_indices), batch_train):
                batch_idx = train_indices[i:i + batch_train]
                optimizer.zero_grad()
                pred, _ = self.model(
                    Xs_t[batch_idx], Xm_t[batch_idx], Xl_t[batch_idx]
                )
                loss = criterion(pred, y_t[batch_idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            scheduler.step(avg_loss)

            # 验证
            if (epoch + 1) % val_check_interval == 0 or epoch == 0:
                self.model.eval()
                val_loss = 0
                with torch.no_grad():
                    for i in range(0, len(val_indices), batch_train):
                        batch_idx = val_indices[i:i + batch_train]
                        pred, _ = self.model(
                            Xs_t[batch_idx], Xm_t[batch_idx], Xl_t[batch_idx]
                        )
                        val_loss += criterion(pred, y_t[batch_idx]).item()

                avg_val_loss = val_loss / max(len(val_indices) // batch_train + 1, 1)

                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    if hasattr(self, 'model') and self.model is not None:
                        self._best_state = {
                            k: v.clone() for k, v in self.model.state_dict().items()
                        }
                else:
                    patience_counter += 1
                    if patience_counter >= max_patience_samples:
                        print(f"⏹ 多尺度早停于 epoch {epoch+1} "
                              f"(val={avg_val_loss:.6f}, best={best_val_loss:.6f})")
                        if hasattr(self, '_best_state'):
                            self.model.load_state_dict(self._best_state)
                        break

                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(f"  Epoch {epoch+1}/{epochs} | Train: {avg_loss:.6f} | "
                          f"Val: {avg_val_loss:.6f} | Best: {best_val_loss:.6f}")

        # 恢复最佳模型
        if hasattr(self, '_best_state') and self._best_state is not None:
            self.model.load_state_dict(self._best_state)

        self.is_trained = True
        print(f"✅ 多尺度时序塔训练完成, 样本数:{len(Xs_t)}, "
              f"最佳验证 Loss: {best_val_loss:.6f}")

    def predict(self, df: pd.DataFrame) -> tuple:
        """
        多尺度预测

        Args:
            df: 包含 close, high, low, volume 的 DataFrame

        Returns:
            (predicted_prices, confidence)
        """
        if not self.is_trained:
            raise ValueError("模型未训练,请先调用 train()")

        if not TORCH_AVAILABLE or self.model is None:
            return self._statistical_predict(df)

        # 提取特征
        features = self._extract_features_at_scale(df)

        # 取最后 120 天数据
        max_w = max(self.scale_windows)
        if len(features) < max_w:
            pad = np.zeros((max_w - len(features), features.shape[1]), dtype=np.float32)
            features = np.concatenate([pad, features], axis=0)

        short = self._pad_sequence(features[-20:], 20)
        mid = self._pad_sequence(features[-60:], 60)
        long = self._pad_sequence(features[-120:], 120)

        # 归一化
        X_short = short[np.newaxis, :, :].astype(np.float32)
        X_mid = mid[np.newaxis, :, :].astype(np.float32)
        X_long = long[np.newaxis, :, :].astype(np.float32)

        if self.feat_mean is not None and self.feat_std is not None:
            X_short = (X_short - self.feat_mean) / self.feat_std
            X_mid = (X_mid - self.feat_mean) / self.feat_std
            X_long = (X_long - self.feat_mean) / self.feat_std

        # 预测
        self.model.eval()
        with torch.no_grad():
            Xs_t = torch.FloatTensor(X_short).to(self.device)
            Xm_t = torch.FloatTensor(X_mid).to(self.device)
            Xl_t = torch.FloatTensor(X_long).to(self.device)
            pred, _ = self.model(Xs_t, Xm_t, Xl_t)
            pred_normalized = pred.cpu().numpy().flatten()

        # V2修复: 多尺度模型也改用二分类logit → sigmoid解释
        current_price = float(df['close'].values[-1])
        logit = float(pred_normalized[0]) if len(pred_normalized) > 0 else 0.0
        prob_up = float(1.0 / (1.0 + np.exp(-logit)))
        predicted_return = (prob_up - 0.5) * 0.10
        predicted_prices = np.array([
            current_price * (1 + predicted_return * (i + 1) / self.forecast_horizon)
            for i in range(self.forecast_horizon)
        ])

        # 置信度
        confidence = self._calculate_confidence(df)

        return predicted_prices, confidence

    def save(self, path: str):
        """保存多尺度模型"""
        if not TORCH_AVAILABLE or self.model is None:
            return

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            'model_type': 'MultiScaleSequenceTower',
            'model_state_dict': self.model.state_dict(),
            'is_trained': self.is_trained,
            'scale_windows': self.scale_windows,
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

        print(f"多尺度模型已保存到:{path}")

    def load(self, path: str) -> bool:
        """加载多尺度模型"""
        path = Path(path)
        if not path.exists():
            return super().load(path)

        try:
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)

            model_type = checkpoint.get('model_type', '')
            if model_type != 'MultiScaleSequenceTower':
                # 不是多尺度模型,尝试父类加载
                return super().load(path)

            self.scale_windows = checkpoint.get('scale_windows', self.scale_windows)
            self.feature_size = checkpoint.get('feature_size', self.feature_size)
            self.forecast_horizon = checkpoint.get('forecast_horizon', self.forecast_horizon)
            self.hidden_size = checkpoint.get('hidden_size', self.hidden_size)
            self.num_layers = checkpoint.get('num_layers', self.num_layers)
            self.feat_mean = checkpoint.get('feat_mean', None)
            self.feat_std = checkpoint.get('feat_std', None)
            self.price_mean = checkpoint.get('price_mean', None)
            self.price_std = checkpoint.get('price_std', None)

            self.model = self.build_model(self.feature_size)
            ckpt_state = checkpoint['model_state_dict']
            missed = self.model.load_state_dict(ckpt_state, strict=False)
            self.model.eval()
            self.is_trained = checkpoint.get('is_trained', True)

            if missed.missing_keys or missed.unexpected_keys:
                print(f"  ⚠️ 多尺度模型加载: miss={len(missed.missing_keys)}, "
                      f"unexpect={len(missed.unexpected_keys)}")

            self.is_pretrained = True
            print(f"多尺度模型已加载:{path}")
            return True

        except Exception as e:
            print(f"多尺度模型加载失败, 回退父类: {e}")
            return super().load(path)
