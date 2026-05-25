#!/usr/bin/env python3
"""
P4: 跨股票联合训练 — 共享 backbone + 股票 embedding
解决单股票 ~389 样本过拟合问题。

架构:
  input(seq_len, features) → Shared BiLSTM → StockEmbedding → Prediction Head

训练流程:
  1. 在所有股票的混合数据上预训练共享 backbone
  2. 每只股票用其 embedding 做个性化预测
  3. 可选的个股微调 (fine-tune head only)
"""
import sys, os, json, time, warnings
warnings.filterwarnings('ignore')

import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None


def get_device():
    if TORCH_AVAILABLE:
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
    return torch.device('cpu')


class StockDataset(Dataset):
    """多股票混合数据集"""

    def __init__(self, stock_sequences: List[Tuple[np.ndarray, np.ndarray, int]]):
        """
        Args:
            stock_sequences: [(X, y, stock_id), ...] 每个元素是一只股票的全部序列
        """
        self.samples = []
        for X_seq, y_seq, stock_id in stock_sequences:
            for i in range(len(X_seq)):
                self.samples.append((X_seq[i], y_seq[i], stock_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        X, y, stock_id = self.samples[idx]
        return (torch.FloatTensor(X),
                torch.FloatTensor([y]),
                torch.LongTensor([stock_id])[0])


class SharedBackboneModel(nn.Module):
    """
    共享 backbone + 股票 embedding 联合模型

    input → SharedBiLSTM → [StockEmbedding | SharedFeatures] → Head → predicted_return
    """

    def __init__(self, feature_size: int, seq_length: int,
                 hidden_size: int = 128, num_layers: int = 2,
                 num_stocks: int = 128, embedding_dim: int = 16,
                 dropout: float = 0.3):
        super().__init__()

        self.feature_size = feature_size
        self.seq_length = seq_length
        self.hidden_size = hidden_size

        # 股票 embedding
        self.stock_embedding = nn.Embedding(num_stocks, embedding_dim)
        nn.init.normal_(self.stock_embedding.weight, 0, 0.1)

        # 共享 BiLSTM backbone
        self.lstm = nn.LSTM(
            input_size=feature_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Layer Normalization
        self.layer_norm = nn.LayerNorm(hidden_size * 2)

        # 注意力池化 (P4 修复版)
        self.attn_query = nn.Linear(hidden_size * 2, 1)

        # 预测头: [LSTM_output + stock_embedding] → return
        head_input = hidden_size * 2 + embedding_dim
        self.head = nn.Sequential(
            nn.Linear(head_input, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),  # 输出1个收益率
        )

        self._init_weights()

    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
        for module in self.head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x, stock_ids):
        """
        Args:
            x: (batch, seq_len, feature_size)
            stock_ids: (batch,) LongTensor, 股票ID

        Returns:
            predicted_return: (batch, 1)
        """
        # Shared BiLSTM
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)
        lstm_out = self.layer_norm(lstm_out)

        # 注意力池化
        attn_scores = self.attn_query(lstm_out).squeeze(-1)  # (batch, seq_len)
        attn_weights = torch.softmax(attn_scores, dim=-1)     # (batch, seq_len)
        context = (lstm_out * attn_weights.unsqueeze(-1)).sum(dim=1)  # (batch, hidden*2)

        # 股票 embedding
        stock_emb = self.stock_embedding(stock_ids)  # (batch, emb_dim)

        # 拼接 → 预测头
        combined = torch.cat([context, stock_emb], dim=-1)
        pred_return = self.head(combined)

        return pred_return


class JointTrainer:
    """跨股票联合训练器"""

    def __init__(self, feature_size: int = 35, seq_length: int = 60,
                 hidden_size: int = 128, num_layers: int = 2,
                 embedding_dim: int = 16, dropout: float = 0.3,
                 model_dir: str = None):
        self.feature_size = feature_size
        self.seq_length = seq_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding_dim = embedding_dim
        self.dropout = dropout

        self.model_dir = Path(model_dir) if model_dir else Path(__file__).parent.parent / 'models'
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.model = None
        self.stock_to_id = {}  # symbol → embedding index
        self.id_to_stock = {}
        self.device = get_device()

    def prepare_data(self, symbols: List[str], days: int = 500,
                     feature_size: int = None) -> List[Tuple]:
        """
        为每只股票准备训练序列

        Returns:
            [(X, y, stock_id), ...]
        """
        from data_loader import DataLoader
        loader = DataLoader(cache_dir='data')

        feature_size = feature_size or self.feature_size
        stock_sequences = []

        for idx, symbol in enumerate(symbols):
            code = symbol.replace('.SH', '').replace('.SZ', '')
            self.stock_to_id[symbol] = idx
            self.id_to_stock[idx] = symbol

            df = loader.load_price_data(symbol, days=days)
            if df is None or len(df) < self.seq_length + 10:
                continue

            close = df['close'].values
            n = len(close)

            # 构建序列
            X_list, y_list = [], []
            for i in range(self.seq_length, n - 5):
                # 用最近 self.seq_length 天的 close 做特征 (可扩展)
                seq = close[i - self.seq_length:i]
                # 简单特征: 价格归一化到 [0,1]
                min_p = seq.min()
                max_p = seq.max()
                if max_p > min_p:
                    seq_norm = (seq - min_p) / (max_p - min_p)
                else:
                    seq_norm = np.zeros_like(seq)

                # 扩展到 feature_size 维
                if feature_size > 1:
                    # 构建多特征: close, returns, ma_deviation
                    features = np.zeros((self.seq_length, feature_size), dtype=np.float32)
                    features[:, 0] = seq_norm
                    # 日收益率
                    rets = np.diff(seq, prepend=seq[0]) / (np.abs(seq) + 1e-8)
                    features[:, 1] = np.clip(rets, -0.1, 0.1) * 10  # 缩放到合理范围
                    # MA偏离
                    for j, period in enumerate([5, 10, 20]):
                        if feature_size > 2 + j:
                            ma = np.convolve(seq, np.ones(period)/period, mode='same')
                            features[:, 2 + j] = (seq - ma) / (np.abs(ma) + 1e-8)
                    # 其余填0
                    features[:, 5:] = 0
                else:
                    features = seq_norm.reshape(-1, 1).astype(np.float32)

                X_list.append(features)

                # Label: 5日收益率
                future_price = close[min(i + 5, n - 1)]
                ret_5d = (future_price - close[i]) / (abs(close[i]) + 1e-8)
                y_list.append(float(np.clip(ret_5d, -0.30, 0.30)))

            if len(X_list) >= 30:
                X_arr = np.array(X_list, dtype=np.float32)
                y_arr = np.array(y_list, dtype=np.float32)
                stock_sequences.append((X_arr, y_arr, idx))

        print(f'准备了 {len(stock_sequences)} 只股票的训练数据')
        return stock_sequences

    def train(self, symbols: List[str], epochs: int = 30, batch_size: int = 128,
              learning_rate: float = 0.001, val_split: float = 0.15,
              days: int = 500) -> dict:
        """
        联合训练

        Returns:
            dict: 训练结果统计
        """
        if not TORCH_AVAILABLE:
            return {'status': 'error', 'message': 'PyTorch not available'}

        print(f'\n🚀 跨股票联合训练: {len(symbols)} 只股票')
        print(f'   Backbone: BiLSTM h={self.hidden_size}×{self.num_layers}')

        # 准备数据
        stock_seqs = self.prepare_data(symbols, days=days)

        if len(stock_seqs) < 3:
            return {'status': 'error', 'message': f'数据不足 ({len(stock_seqs)}只)'}

        # 构建模型
        num_stocks = max(len(symbols), len(stock_seqs) + 10)
        self.model = SharedBackboneModel(
            feature_size=self.feature_size,
            seq_length=self.seq_length,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            num_stocks=num_stocks,
            embedding_dim=self.embedding_dim,
            dropout=self.dropout
        ).to(self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f'   参数量: {total_params:,}')

        # 分割 train/val (按股票)
        np.random.seed(42)
        indices = list(range(len(stock_seqs)))
        np.random.shuffle(indices)
        n_val = max(1, int(len(indices) * val_split))
        train_idx = indices[n_val:]
        val_idx = indices[:n_val]

        train_dataset = StockDataset([stock_seqs[i] for i in train_idx])
        val_dataset = StockDataset([stock_seqs[i] for i in val_idx])

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        print(f'   训练样本: {len(train_dataset):,}, 验证样本: {len(val_dataset):,}')

        # 训练
        criterion = nn.HuberLoss(delta=0.02)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        best_val_loss = float('inf')
        best_state = None
        patience = 0
        max_patience = 10

        t0 = time.time()
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0
            for batch_X, batch_y, batch_ids in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                batch_ids = batch_ids.to(self.device)

                optimizer.zero_grad()
                pred = self.model(batch_X, batch_ids)
                loss = criterion(pred, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()

            avg_train = train_loss / len(train_loader)

            # 验证
            self.model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_X, batch_y, batch_ids in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    batch_ids = batch_ids.to(self.device)
                    pred = self.model(batch_X, batch_ids)
                    val_loss += criterion(pred, batch_y).item()
            avg_val = val_loss / len(val_loader)

            scheduler.step(avg_val)

            if avg_val < best_val_loss:
                best_val_loss = avg_val
                patience = 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                patience += 1

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f'  Epoch {epoch+1:3d}/{epochs} | Train: {avg_train:.6f} | Val: {avg_val:.6f} | Best: {best_val_loss:.6f}')

            if patience >= max_patience:
                print(f'  早停于 epoch {epoch+1}')
                break

        elapsed = time.time() - t0

        if best_state:
            self.model.load_state_dict(best_state)

        # 保存
        self.save()

        print(f'✅ 联合训练完成 ({elapsed:.0f}s) Val Loss: {best_val_loss:.6f}')
        return {
            'status': 'success',
            'final_val_loss': best_val_loss,
            'epochs_trained': epoch + 1,
            'n_stocks': len(stock_seqs),
            'n_samples': len(train_dataset),
            'total_params': total_params,
            'time_seconds': elapsed,
        }

    def predict(self, symbol: str, df, days: int = 60) -> Tuple[float, float]:
        """
        用联合模型预测单只股票

        Returns:
            (predicted_return, confidence)
        """
        if self.model is None:
            return 0.0, 0.0

        stock_id = self.stock_to_id.get(symbol, 0)
        close = df['close'].values[-self.seq_length - 10:]

        if len(close) < self.seq_length:
            return 0.0, 0.0

        # 构建特征
        seq = close[-self.seq_length:]
        min_p, max_p = seq.min(), seq.max()
        seq_norm = (seq - min_p) / (max_p - min_p + 1e-8)

        features = np.zeros((1, self.seq_length, self.feature_size), dtype=np.float32)
        features[0, :, 0] = seq_norm
        rets = np.diff(seq, prepend=seq[0]) / (np.abs(seq) + 1e-8)
        features[0, :, 1] = np.clip(rets, -0.1, 0.1) * 10

        self.model.eval()
        with torch.no_grad():
            X = torch.FloatTensor(features).to(self.device)
            ids = torch.LongTensor([stock_id]).to(self.device)
            pred = self.model(X, ids)
            pred_return = float(pred.cpu().numpy()[0, 0])

        pred_return = float(np.clip(pred_return, -0.25, 0.25))
        confidence = 0.40 + abs(pred_return) * 2.0
        confidence = float(np.clip(confidence, 0.35, 0.80))

        return pred_return, confidence

    def save(self, path: str = None):
        """保存联合模型"""
        path = path or str(self.model_dir / 'joint_model.pth')
        torch.save({
            'model_state': self.model.state_dict(),
            'stock_to_id': self.stock_to_id,
            'id_to_stock': self.id_to_stock,
            'feature_size': self.feature_size,
            'seq_length': self.seq_length,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'embedding_dim': self.embedding_dim,
        }, path)
        print(f'联合模型已保存: {path}')

    def load(self, path: str = None):
        """加载联合模型"""
        path = path or str(self.model_dir / 'joint_model.pth')
        path = Path(path)
        if not path.exists():
            return False

        ckpt = torch.load(path, map_location='cpu')
        self.stock_to_id = ckpt['stock_to_id']
        self.id_to_stock = {int(k): v for k, v in ckpt['id_to_stock'].items()}
        self.feature_size = ckpt['feature_size']
        self.seq_length = ckpt['seq_length']
        self.hidden_size = ckpt['hidden_size']
        self.num_layers = ckpt['num_layers']
        self.embedding_dim = ckpt['embedding_dim']

        num_stocks = max(self.stock_to_id.values()) + 20
        self.model = SharedBackboneModel(
            feature_size=self.feature_size,
            seq_length=self.seq_length,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            num_stocks=num_stocks,
            embedding_dim=self.embedding_dim,
        )
        self.model.load_state_dict(ckpt['model_state'], strict=False)
        self.model.to(self.device)
        self.model.eval()
        print(f'联合模型已加载: {path} ({len(self.stock_to_id)}只股票)')
        return True

    def finetune_stock(self, symbol: str, df, epochs: int = 10, lr: float = 0.0001):
        """对单只股票微调 head (freeze backbone)"""
        if self.model is None:
            return

        stock_id = self.stock_to_id.get(symbol)
        if stock_id is None:
            return

        # Freeze backbone
        for param in self.model.lstm.parameters():
            param.requires_grad = False

        close = df['close'].values
        n = len(close)

        X_list, y_list = [], []
        for i in range(self.seq_length, n - 5):
            seq = close[i - self.seq_length:i]
            min_p, max_p = seq.min(), seq.max()
            seq_norm = (seq - min_p) / (max_p - min_p + 1e-8)
            features = np.zeros((self.seq_length, self.feature_size), dtype=np.float32)
            features[:, 0] = seq_norm
            X_list.append(features)
            future_p = close[min(i + 5, n - 1)]
            y_list.append(float(np.clip((future_p - close[i]) / (abs(close[i]) + 1e-8), -0.3, 0.3)))

        if len(X_list) < 10:
            return

        X = torch.FloatTensor(np.array(X_list)).to(self.device)
        y = torch.FloatTensor(np.array(y_list)).unsqueeze(1).to(self.device)
        ids = torch.LongTensor([stock_id] * len(X_list)).to(self.device)

        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=lr
        )
        criterion = nn.HuberLoss(delta=0.02)

        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()
            pred = self.model(X, ids)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f'  Fine-tune {symbol} Epoch {epoch+1}/{epochs}: loss={loss.item():.6f}')

        # Unfreeze
        for param in self.model.lstm.parameters():
            param.requires_grad = True


if __name__ == '__main__':
    print('Joint Trainer P4 — 跨股票联合训练')
    print('用法:')
    print('  trainer = JointTrainer()')
    print('  trainer.train(stock_list, epochs=30)  # 预训练')
    print('  ret, conf = trainer.predict(symbol, df)  # 预测')
