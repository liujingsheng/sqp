#!/usr/bin/env python3
"""
Transformer Tower - PyTorch 版（真正可训练）
使用 PyTorch 实现完整的 Transformer Encoder + 预测头
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple
import pickle
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None


def get_best_device():
    """自动选择设备"""
    if TORCH_AVAILABLE:
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
    return torch.device('cpu')


class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        """
        return x + self.pe[:, :x.size(1), :]


class TransformerEncoderLayer(nn.Module):
    """Transformer 编码器层"""
    def __init__(self, d_model: int, num_heads: int = 8, d_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """
        Args:
            x: (batch, seq_len, d_model)
            mask: 注意力掩码
        """
        # 自注意力 + 残差 + 层归一化
        attn_output, _ = self.self_attn(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 前馈网络 + 残差 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class TransformerTowerPyTorch(nn.Module):
    """
    Transformer Tower - PyTorch 实现
    用于捕捉长期时序依赖和价格模式
    P4: 支持 Huber 回归 + 二分类双模式
    """
    def __init__(self, d_model: int = 64, num_heads: int = 8, num_layers: int = 3,
                 d_ff: int = 256, dropout: float = 0.1, sequence_length: int = 60,
                 forecast_horizon: int = 5, feature_size: int = 45,
                 use_regression: bool = True):
        super().__init__()

        self.d_model = d_model
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.feature_size = feature_size
        self._use_regression = use_regression

        # 输入投影
        self.input_proj = nn.Linear(feature_size, d_model)

        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_len=sequence_length + 10)

        # Transformer 编码器层
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # 输出层：1个值 (回归→收益率, 分类→logit)
        self.output_layer = nn.Linear(d_model, 1)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 状态
        self.is_trained = False
        self.train_losses = []
        self.best_val_loss = float('inf')
        self.device = get_best_device()
        self.to(self.device)

        mode = "回归(Huber)" if self._use_regression else "分类(BCE)"
        print(f"🚀 Transformer Tower (PyTorch) [{mode}] 初始化完成")
        print(f"   设备: {self.device}, 参数量: {sum(p.numel() for p in self.parameters()):,}")
    
    def prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        准备特征矩阵（45维）
        修复：添加数据标准化，防止数值爆炸
        """
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        volume = df['volume'].values
        n = len(close)
        
        features = []
        
        # 1. 价格特征（标准化）
        mean_close = np.mean(close) + 1e-8
        features.append(close / mean_close)  # 相对价格
        features.append(high / (close + 1e-8))
        features.append(low / (close + 1e-8))
        
        # 2. 收益率（已标准化）
        returns = np.diff(close) / (close[:-1] + 1e-8)
        returns = np.insert(returns, 0, 0)
        features.append(returns)
        
        # 3. 均线偏离（已标准化）
        for period in [5, 10, 20, 60]:
            ma = pd.Series(close).rolling(period).mean().bfill().values
            deviation = (close - ma) / (ma + 1e-8)
            # 裁剪到[-3, 3]范围（防止异常值）
            deviation = np.clip(deviation, -3, 3)
            features.append(deviation)
        
        # 4. 波动率（标准化）
        for period in [5, 10, 20]:
            vol = pd.Series(returns).rolling(period).std().fillna(0).values
            # 标准化波动率
            vol_mean = np.mean(vol) + 1e-8
            vol_std = np.std(vol) + 1e-8
            vol_normalized = (vol - vol_mean) / vol_std
            features.append(np.clip(vol_normalized, -5, 5))
        
        # 5. RSI（已标准化到[0,1]）
        rsi = self._calc_rsi(close, 14)
        features.append(rsi * 2 - 1)  # 转换到[-1, 1]
        
        # 6. MACD（标准化）
        ema12 = pd.Series(close).ewm(span=12).mean().values
        ema26 = pd.Series(close).ewm(span=26).mean().values
        macd = ema12 - ema26
        macd_mean = np.mean(macd) + 1e-8
        macd_std = np.std(macd) + 1e-8
        features.append((macd - macd_mean) / macd_std)
        
        # 7. 成交量比（裁剪）
        vol_ma20 = pd.Series(volume).rolling(20).mean().fillna(1).values
        vol_ratio = volume / (vol_ma20 + 1e-8)
        features.append(np.clip(vol_ratio, 0, 10))  # 裁剪到[0, 10]
        
        # 8. 如果有额外特征，填充0
        while len(features) < self.feature_size:
            features.append(np.zeros(n))
        
        feature_matrix = np.stack(features[:self.feature_size], axis=1).astype(np.float32)
        
        # 最终检查：替换inf和nan
        feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=3.0, neginf=-3.0)
        
        return feature_matrix  # (n, feature_size)
    
    def _calc_rsi(self, prices, period=14):
        """计算 RSI"""
        deltas = np.diff(prices)
        deltas = np.insert(deltas, 0, 0)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = pd.Series(gains).rolling(period).mean().fillna(0).values
        avg_loss = pd.Series(losses).rolling(period).mean().fillna(0).values
        rs = avg_gain / (avg_loss + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        return rsi / 100.0
    
    def prepare_sequences(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        准备训练序列

        Returns:
            X: (n_samples, seq_len, feature_size)
            y: (n_samples,) - 回归模式:5日收益率, 分类模式:0/1涨跌
        """
        feature_matrix = self.prepare_features(df)  # (n, feature_size)
        close = df['close'].values
        n = len(close)

        X, y = [], []
        has_class_label = 'label_up_5d' in df.columns

        for i in range(self.sequence_length, n - self.forecast_horizon + 1):
            X.append(feature_matrix[i-self.sequence_length:i, :])

            current_price = close[i-1]
            future_price = close[i + self.forecast_horizon - 1]
            ret_5d = (future_price - current_price) / (current_price + 1e-8)

            if has_class_label:
                y.append(df['label_up_5d'].iloc[i])
            elif self._use_regression:
                y.append(float(np.clip(ret_5d, -0.30, 0.30)))
            else:
                y.append(1.0 if ret_5d > 0 else 0.0)

        return np.array(X), np.array(y, dtype=np.float32)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: (batch, seq_len, feature_size)
        Returns:
            output: (batch, forecast_horizon)
        """
        # 输入投影
        x = self.input_proj(x)  # (batch, seq_len, d_model)
        
        # 位置编码
        x = self.pos_encoding(x)
        
        # Dropout
        x = self.dropout(x)
        
        # Transformer 编码器
        for layer in self.encoder_layers:
            x = layer(x)
        
        # 使用最后一个时间步
        last_output = x[:, -1, :]  # (batch, d_model)
        
        # 输出层：1个值 (回归→收益率, 分类→logit)
        output = self.output_layer(last_output)  # (batch, 1)
        output = output.squeeze(1)  # (batch,)

        return output
    
    def train_model(self, df: pd.DataFrame, epochs: int = 50, batch_size: int = 32,
                   learning_rate: float = 0.001) -> dict:
        """
        P4: 训练 Transformer 模型 - 支持回归/分类双模式

        Returns:
            dict with status, final_loss, samples
        """
        mode = "回归(Huber)" if self._use_regression else "分类(BCE)"
        print(f"\n🚀 开始训练 Transformer Tower [{mode}]...")

        X, y = self.prepare_sequences(df)
        n_samples = len(X)

        if n_samples < batch_size * 2:
            print(f"⚠️ 样本数 {n_samples} 不足，跳过训练")
            return {'status': 'skipped', 'message': f'样本不足({n_samples})', 'samples': n_samples}

        val_size = max(batch_size, int(n_samples * 0.15))
        train_X = X[:-val_size]
        train_y = y[:-val_size]
        val_X = X[-val_size:]
        val_y = y[-val_size:]

        print(f"   样本数: {n_samples} (train={len(train_X)}, val={len(val_X)})")

        X_train = torch.FloatTensor(train_X).to(self.device)
        y_train = torch.FloatTensor(train_y).to(self.device)
        X_val = torch.FloatTensor(val_X).to(self.device)
        y_val = torch.FloatTensor(val_y).to(self.device)

        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        if self._use_regression:
            criterion = nn.HuberLoss(delta=0.02)
        else:
            criterion = nn.BCEWithLogitsLoss()

        losses = []
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 10
        best_state = None

        for epoch in range(epochs):
            epoch_loss = 0
            n_batches = 0

            self.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                pred = self.forward(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            losses.append(avg_loss)

            self.eval()
            with torch.no_grad():
                val_pred = self.forward(X_val)
                val_loss = criterion(val_pred, y_val).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.clone() for k, v in self.state_dict().items()}
            else:
                patience_counter += 1

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"   Epoch {epoch+1}/{epochs}, Train: {avg_loss:.6f}, Val: {val_loss:.6f}")

            if patience_counter >= max_patience:
                print(f"⏹ 早停 epoch {epoch+1} (val={val_loss:.6f}, best={best_val_loss:.6f})")
                break

        if best_state is not None:
            self.load_state_dict(best_state)
            print(f"↩ 已恢复最佳验证集模型 (val_loss={best_val_loss:.6f})")

        self.is_trained = True
        self.train_losses = losses
        self.best_val_loss = best_val_loss if best_val_loss != float('inf') else avg_loss

        print(f"✅ Transformer 训练完成 [{mode}] Val: {self.best_val_loss:.6f}, 样本: {n_samples}")
        return {'status': 'success', 'final_loss': self.best_val_loss, 'samples': n_samples}
    
    def predict(self, df: pd.DataFrame) -> tuple:
        """
        预测未来价格和方向信号

        Returns:
            signal: 方向信号 (+1 涨, -1 跌)
            confidence: 置信度 (0-1)
            predicted_return: 预测收益率
        """
        if not self.is_trained:
            return 0, 0.0, 0.0

        feature_matrix = self.prepare_features(df)

        if len(feature_matrix) < self.sequence_length:
            return 0, 0.0, 0.0

        last_seq = feature_matrix[-self.sequence_length:, :]
        X = torch.FloatTensor(last_seq).unsqueeze(0).to(self.device)

        self.eval()
        with torch.no_grad():
            output = self.forward(X)
            pred_val = float(output.cpu().numpy()[0])

        if self._use_regression:
            # 回归模式: 直接输出预测收益率
            predicted_return = float(np.clip(pred_val, -0.25, 0.25))
            signal = 1.0 if predicted_return > 0.005 else (-1.0 if predicted_return < -0.005 else 0.0)
            confidence = 0.45 + abs(predicted_return) * 2.0
            confidence = float(np.clip(confidence, 0.35, 0.85))
        else:
            # 分类模式: logit → sigmoid
            prob_up = float(1.0 / (1.0 + np.exp(-pred_val)))
            signal = 1.0 if prob_up > 0.5 else -1.0
            confidence = max(prob_up, 1 - prob_up)
            predicted_return = (prob_up - 0.5) * 0.10

        return signal, confidence, predicted_return
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'd_model': self.d_model,
            'num_heads': getattr(self, 'num_heads', 4),
            'num_layers': len(self.encoder_layers),
            'd_ff': self.encoder_layers[0].feed_forward[0].out_features if self.encoder_layers else 256,
            'sequence_length': self.sequence_length,
            'forecast_horizon': self.forecast_horizon,
            'feature_size': self.feature_size,
            'is_trained': self.is_trained,
            'train_losses': self.train_losses,
            'use_regression': self._use_regression,
            'best_val_loss': getattr(self, 'best_val_loss', float('inf')),
        }, path)
        print(f"✅ Transformer 模型已保存: {path}")
    
    def load_model(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)

        if 'model_state_dict' in checkpoint:
            self.load_state_dict(checkpoint['model_state_dict'])
            self.is_trained = checkpoint.get('is_trained', True)
            self.train_losses = checkpoint.get('train_losses', [])
            self._use_regression = checkpoint.get('use_regression', False)
            self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        else:
            self.load_state_dict(checkpoint)
            self.is_trained = True

        self.device = get_best_device()
        self.to(self.device)
        
        print(f"✅ Transformer 模型已加载: {path}")


def test_transformer_pytorch():
    """测试 PyTorch 版 Transformer"""
    print("\n" + "="*60)
    print("Transformer Tower (PyTorch) 测试")
    print("="*60)
    
    if not TORCH_AVAILABLE:
        print("❌ PyTorch 不可用，无法测试")
        return None
    
    # 创建模拟数据
    np.random.seed(42)
    dates = pd.date_range('2025-01-01', periods=300, freq='D')
    close_prices = np.cumsum(np.random.randn(300) * 0.02) + 100
    
    df = pd.DataFrame({
        'date': dates,
        'open': close_prices + np.random.randn(300) * 0.5,
        'high': close_prices + np.abs(np.random.randn(300) * 0.8),
        'low': close_prices - np.abs(np.random.randn(300) * 0.8),
        'close': close_prices,
        'volume': np.random.randint(1000000, 5000000, 300)
    })
    
    # 初始化
    tower = TransformerTowerPyTorch(
        d_model=64,
        num_heads=4,
        num_layers=2,
        sequence_length=60,
        forecast_horizon=5,
        feature_size=35
    )
    
    # 训练
    losses = tower.train_model(df, epochs=30, batch_size=32, learning_rate=0.001)
    
    # 预测
    pred_returns = tower.predict(df)
    
    print(f"\n预测收益率: {pred_returns}")
    print(f"当前价格: {df['close'].iloc[-1]:.2f}")
    print(f"预测价格: {df['close'].iloc[-1] * (1 + pred_returns)}")
    
    # 保存测试
    test_path = '/tmp/transformer_pytorch_test.pth'
    tower.save(test_path)
    
    # 加载测试
    tower2 = TransformerTowerPyTorch()
    tower2.load_model(test_path)
    pred2 = tower2.predict(df)
    
    print(f"\n加载后预测: {pred2}")
    
    print("\n✅ PyTorch Transformer 测试完成")
    return tower


if __name__ == '__main__':
    test_transformer_pytorch()
