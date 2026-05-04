"""
PyTorch Transformer 塔 - 基于多头自注意力的时序预测

改进点:
1. 使用 PyTorch 原生 TransformerEncoder
2. 支持 GPU (CUDA/MPS) 训练
3. 可训练，保存模型
4. 与 fusion_model.py 接口兼容
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple
import json
import math

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

TORCH_AVAILABLE = True


def get_device():
    """自动选择最佳设备"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


class StockTimeSeriesDataset(Dataset):
    """股票时序数据集"""

    def __init__(self, prices: np.ndarray, seq_len: int = 60, pred_len: int = 5):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.X, self.y = self._prepare_sequences(prices)

    def _prepare_sequences(self, prices):
        X, y = [], []
        for i in range(len(prices) - self.seq_len - self.pred_len):
            seq = prices[i:i + self.seq_len]
            # 使用未来5天的简单收益率 (已归一化数据，直接预测下一时刻差值)
            future_mean = np.mean(prices[i + self.seq_len:i + self.seq_len + self.pred_len])
            target_change = future_mean - seq[-1]
            # 将目标约束在合理范围 [-3, 3] (归一化后的价格变动)
            target_change = np.clip(target_change, -3.0, 3.0)
            X.append(seq)
            y.append(target_change)
        return np.array(X), np.array(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.X[idx]),
            torch.FloatTensor([self.y[idx]])
        )


class TransformerPredictor(nn.Module):
    """PyTorch Transformer 时序预测模型"""

    def __init__(self,
                 input_dim: int = 1,
                 d_model: int = 128,
                 nhead: int = 8,
                 num_layers: int = 4,
                 dim_feedforward: int = 256,
                 dropout: float = 0.1,
                 seq_len: int = 60):
        super().__init__()

        self.seq_len = seq_len
        self.d_model = d_model
        self.input_proj = nn.Linear(input_dim, d_model)

        # 位置编码
        self.pos_encoder = PositionalEncodingPE(d_model, dropout, max_len=seq_len)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Tanh()  # 输出归一化到 [-1, 1]
        )

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            (batch, 1) - 预测收益率
        """
        # 输入投影到 d_model 维度
        x = self.input_proj(x)  # (batch, seq_len, d_model)

        # 添加位置编码
        x = self.pos_encoder(x)

        # Transformer Encoder
        x = self.transformer_encoder(x)  # (batch, seq_len, d_model)

        # 取最后一个时间步的输出
        x = x[:, -1, :]  # (batch, d_model)

        # 输出预测
        out = self.output_layer(x)  # (batch, 1)
        return out


class PositionalEncodingPE(nn.Module):
    """位置编码 (PyTorch 版)"""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 500):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) *
                             (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerTowerPyTorch:
    """
    PyTorch Transformer 塔
    兼容 fusion_model.py 的 interface
    """

    def __init__(self,
                 d_model: int = 128,
                 nhead: int = 8,
                 num_layers: int = 4,
                 seq_len: int = 60,
                 pred_horizon: int = 5,
                 model_dir: str = None):
        self.device = get_device()
        self.d_model = d_model
        self.seq_len = seq_len
        self.pred_horizon = pred_horizon

        # 模型目录
        if model_dir:
            self.model_dir = Path(model_dir)
        else:
            self.model_dir = Path(__file__).parent.parent / 'models'

        self.model_dir.mkdir(parents=True, exist_ok=True)

        # 模型
        self.model = TransformerPredictor(
            input_dim=1,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            seq_len=seq_len
        ).to(self.device)

        self.trained = False

    def _prepare_prices(self, price_df: pd.DataFrame) -> np.ndarray:
        """从 DataFrame 提取价格序列"""
        if 'close' in price_df.columns:
            prices = price_df['close'].values
        elif '收盘' in price_df.columns:
            prices = price_df['收盘'].values
        else:
            prices = price_df.iloc[:, 1].values  # 假设第二列为收盘价

        # 归一化
        prices = prices.astype(np.float32)
        return prices

    def train(self, price_df: pd.DataFrame, epochs: int = 100,
              batch_size: int = 32, lr: float = 0.001,
              verbose: bool = True) -> Dict:
        """训练 Transformer 模型"""
        prices = self._prepare_prices(price_df)
        if len(prices) < self.seq_len + self.pred_horizon + 5:
            return {'status': 'error', 'message': f'数据不足: {len(prices)} < {self.seq_len + self.pred_horizon + 5}'}

        # 归一化
        price_mean = prices.mean()
        price_std = prices.std() + 1e-8
        prices_norm = (prices - price_mean) / price_std

        # 创建数据集
        dataset = StockTimeSeriesDataset(prices_norm, self.seq_len, self.pred_horizon)
        if len(dataset) < 10:
            return {'status': 'error', 'message': f'样本不足: {len(dataset)}'}

        dataloader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True)

        # 优化器
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.MSELoss()

        self.model.train()
        best_loss = float('inf')

        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in dataloader:
                batch_X = batch_X.to(self.device).unsqueeze(-1)  # (batch, seq_len, 1)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                output = self.model(batch_X)
                loss = criterion(output, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()

            scheduler.step()
            avg_loss = epoch_loss / len(dataloader)

            if avg_loss < best_loss:
                best_loss = avg_loss

            if verbose and (epoch + 1) % 10 == 0:
                print(f"  Transformer Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}, Best: {best_loss:.6f}")

        self.trained = True

        return {
            'status': 'success',
            'final_loss': best_loss,
            'samples': len(dataset),
            'epochs': epochs,
            'device': str(self.device)
        }

    def predict(self, price_df: pd.DataFrame) -> Tuple[float, float]:
        """
        预测信号

        Args:
            price_df: 价格数据

        Returns:
            (signal, confidence)
            signal: -1 到 1, 负值看空, 正值看多
            confidence: 0 到 1
        """
        if not self.trained:
            # 使用统计方法的 fallback
            return self._statistical_predict(price_df)

        prices = self._prepare_prices(price_df)
        if len(prices) < self.seq_len:
            return 0.0, 0.3

        # 归一化
        price_mean = prices[-self.seq_len:].mean()
        price_std = prices[-self.seq_len:].std() + 1e-8
        prices_norm = (prices[-self.seq_len:] - price_mean) / price_std

        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(prices_norm).unsqueeze(0).unsqueeze(-1).to(self.device)  # (1, seq_len, 1)
            pred_return = self.model(x).item()

        # 置信度基于近期趋势稳定性
        recent_vol = prices[-20:].std() / prices[-20:].mean() if len(prices) >= 20 else 0.03
        confidence = min(max(0.4, 0.7 - recent_vol * 2), 0.85)

        # signal 是 -1~1 的预测收益率方向
        signal = np.clip(pred_return * 2, -1.0, 1.0)

        return float(signal), float(confidence)

    def _statistical_predict(self, price_df: pd.DataFrame) -> Tuple[float, float]:
        """统计降级预测"""
        prices = self._prepare_prices(price_df)
        if len(prices) < 10:
            return 0.0, 0.3

        # 简单动量判断
        ma5 = np.mean(prices[-5:]) if len(prices) >= 5 else prices[-1]
        ma20 = np.mean(prices[-20:]) if len(prices) >= 20 else prices[-1]

        # RSI
        if len(prices) >= 15:
            delta = np.diff(prices[-15:])
            gains = np.sum(delta[delta > 0])
            losses = -np.sum(delta[delta < 0]) + 1e-8
            rsi = 100 - (100 / (1 + gains / losses))
        else:
            rsi = 50

        # 信号
        price_trend = (ma5 - ma20) / (ma20 + 1e-8)
        signal = np.clip(price_trend * 5, -0.6, 0.6)

        # RSI 超买超卖修正
        if rsi > 70:
            signal -= 0.2
        elif rsi < 30:
            signal += 0.2

        confidence = 0.4  # 统计方法低置信度
        return float(signal), confidence

    def save(self, path: str = None):
        """保存模型"""
        if path is None:
            path = str(self.model_dir / 'transformer_pytorch.pth')
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'd_model': self.d_model,
            'seq_len': self.seq_len,
            'trained': self.trained,
            'device': str(self.device),
        }, path)
        return path

    def load(self, path: str = None):
        """加载模型"""
        if path is None:
            path = str(self.model_dir / 'transformer_pytorch.pth')
        p = Path(path)
        if not p.exists():
            return False

        checkpoint = torch.load(p, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.d_model = checkpoint.get('d_model', self.d_model)
        self.seq_len = checkpoint.get('seq_len', self.seq_len)
        self.trained = checkpoint.get('trained', False)
        self.model = self.model.to(self.device)
        return True

    def analyze(self, symbol: str, days: int = 60) -> Dict:
        """
        兼容原有 TransformerTowerEnhanced 接口

        Returns: {
            'status': 'success',
            'analysis': {
                'signal': 'bullish'/'bearish'/'neutral',
                'confidence': 0-1,
                'trend_strength': float,
                ...
            }
        }
        """
        from src.data_loader import DataLoader

        loader = DataLoader(source='akshare')
        df = loader.load_price_data(symbol, days=days)

        if df is None or len(df) < 20:
            return {
                'symbol': symbol,
                'status': 'error',
                'message': '数据不足'
            }

        signal, confidence = self.predict(df)

        if signal > 0.2:
            signal_str = 'bullish'
        elif signal < -0.2:
            signal_str = 'bearish'
        else:
            signal_str = 'neutral'

        # 趋势强度
        prices = df['close'].values if 'close' in df.columns else df.iloc[:, 1].values
        trend_strength = (prices[-1] - prices[-20]) / prices[-20] * 100 if len(prices) >= 20 else 0

        return {
            'symbol': symbol,
            'status': 'success',
            'analysis': {
                'signal': signal_str,
                'confidence': confidence,
                'trend_strength': float(trend_strength),
                'transformer_raw_signal': signal,
            }
        }


# 兼容旧接口命名
TransformerTowerEnhanced = TransformerTowerPyTorch
