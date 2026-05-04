#!/usr/bin/env python3
"""
Phase 8.1: Transformer 时序模型
- 多头注意力机制
- 位置编码
- 方向+幅度多任务学习
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import urllib.request
import json
import math
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("📊 Phase 8.1: Transformer 时序模型")
print("="*70)

# ==================== 数据获取 ====================
def get_klines(code, days=300):
    try:
        url = f"https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData?symbol={code}&scale=240&datalen={days}"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode('utf-8'))
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['day'])
        for col in ['close', 'high', 'low', 'open']:
            df[col] = df[col].astype(float)
        df['volume'] = df['volume'].astype(int)
        return df.sort_values('date').reset_index(drop=True)
    except:
        return None

# ==================== 特征工程 ====================
def prepare_features(df):
    df = df.copy()
    
    # 价格特征
    df['returns'] = df['close'].pct_change()
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # 均线
    for p in [5, 10, 20, 60]:
        df[f'ma{p}'] = df['close'].rolling(p).mean()
        df[f'bias{p}'] = (df['close'] - df[f'ma{p}']) / df[f'ma{p}']
    
    # RSI
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, 0.01)
    df['rsi'] = 100 - 100 / (1 + rs)
    
    # MACD
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # 波动率
    df['volatility'] = df['returns'].rolling(20).std()
    df['atr'] = (df['high'] - df['low']).rolling(14).mean()
    
    # 成交量
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / df['vol_ma']
    
    # KDJ
    low_9 = df['low'].rolling(9).min()
    high_9 = df['high'].rolling(9).max()
    rsv = (df['close'] - low_9) / (high_9 - low_9 + 0.01) * 100
    df['kdj_k'] = rsv.ewm(alpha=1/3, adjust=False).mean()
    df['kdj_d'] = df['kdj_k'].ewm(alpha=1/3, adjust=False).mean()
    df['kdj_j'] = 3 * df['kdj_k'] - 2 * df['kdj_d']
    
    return df

# ==================== Transformer 模型 ====================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(1), :].unsqueeze(0)

class StockTransformer(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=3, dropout=0.1):
        super().__init__()
        
        # 输入嵌入
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 多任务输出头
        self.direction_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 3)  # 涨/跌/震荡
        )
        
        self.magnitude_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)  # 预测幅度
        )
        
        self.volatility_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)  # 预测波动率
        )
    
    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        x = self.input_embedding(x)
        x = self.pos_encoding(x)
        x = self.transformer(x)
        
        # 取最后一个时间步
        x = x[:, -1, :]
        
        direction = self.direction_head(x)
        magnitude = self.magnitude_head(x)
        volatility = self.volatility_head(x)
        
        return direction, magnitude, volatility

# ==================== 数据集 ====================
class StockDataset(Dataset):
    def __init__(self, features, labels_direction, labels_magnitude, labels_volatility, seq_len=30):
        self.features = features
        self.labels_direction = labels_direction
        self.labels_magnitude = labels_magnitude
        self.labels_volatility = labels_volatility
        self.seq_len = seq_len
    
    def __len__(self):
        return len(self.features) - self.seq_len
    
    def __getitem__(self, idx):
        x = self.features[idx:idx+self.seq_len]
        y_dir = self.labels_direction[idx+self.seq_len]
        y_mag = self.labels_magnitude[idx+self.seq_len]
        y_vol = self.labels_volatility[idx+self.seq_len]
        return torch.FloatTensor(x), torch.LongTensor([y_dir])[0], torch.FloatTensor([y_mag])[0], torch.FloatTensor([y_vol])[0]

# ==================== 训练 ====================
def train_transformer(code='sz301308', epochs=20):
    print(f"\n📡 加载数据 ({code})...")
    df = get_klines(code, 300)
    
    if df is None:
        print("❌ 数据加载失败")
        return None
    
    print(f"✅ 加载 {len(df)} 条数据")
    
    # 特征工程
    df = prepare_features(df)
    df = df.dropna()
    
    # 特征列
    feature_cols = [c for c in df.columns if c.startswith(('ma', 'bias', 'rsi', 'macd', 'kdj', 'vol', 'atr', 'returns', 'log_return'))]
    features = df[feature_cols].values
    
    # 标准化
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    features = scaler.fit_transform(features)
    
    # 标签
    future_return = df['close'].shift(-5) / df['close'] - 1
    labels_direction = np.zeros(len(df))
    labels_direction[future_return > 0.02] = 0  # 涨
    labels_direction[future_return < -0.02] = 2  # 跌
    labels_direction[(future_return >= -0.02) & (future_return <= 0.02)] = 1  # 震荡
    
    labels_magnitude = future_return.abs().values
    labels_volatility = df['volatility'].values
    
    # 数据集
    dataset = StockDataset(features, labels_direction, labels_magnitude, labels_volatility, seq_len=30)
    train_size = int(len(dataset) * 0.8)
    train_dataset = torch.utils.data.Subset(dataset, range(train_size))
    test_dataset = torch.utils.data.Subset(dataset, range(train_size, len(dataset)))
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StockTransformer(input_dim=len(feature_cols)).to(device)
    
    # 损失函数
    criterion_dir = nn.CrossEntropyLoss()
    criterion_mag = nn.MSELoss()
    criterion_vol = nn.MSELoss()
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    print(f"\n🎯 开始训练 (设备: {device})...")
    print(f"   训练样本: {len(train_dataset)}")
    print(f"   测试样本: {len(test_dataset)}")
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch_x, batch_y_dir, batch_y_mag, batch_y_vol in train_loader:
            batch_x = batch_x.to(device)
            batch_y_dir = batch_y_dir.to(device)
            batch_y_mag = batch_y_mag.to(device)
            batch_y_vol = batch_y_vol.to(device)
            
            optimizer.zero_grad()
            
            pred_dir, pred_mag, pred_vol = model(batch_x)
            
            loss_dir = criterion_dir(pred_dir, batch_y_dir)
            loss_mag = criterion_mag(pred_mag.squeeze(), batch_y_mag)
            loss_vol = criterion_vol(pred_vol.squeeze(), batch_y_vol)
            
            loss = loss_dir + 0.5 * loss_mag + 0.3 * loss_vol
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        scheduler.step()
        
        # 验证
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_x, batch_y_dir, batch_y_mag, batch_y_vol in test_loader:
                batch_x = batch_x.to(device)
                batch_y_dir = batch_y_dir.to(device)
                
                pred_dir, _, _ = model(batch_x)
                _, predicted = torch.max(pred_dir, 1)
                total += batch_y_dir.size(0)
                correct += (predicted == batch_y_dir).sum().item()
        
        accuracy = correct / total if total > 0 else 0
        print(f"   Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | Acc: {accuracy:.1%}")
    
    print(f"\n✅ 训练完成")
    print(f"   最终准确率: {accuracy:.1%}")
    
    # 保存模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': scaler,
        'feature_cols': feature_cols,
        'accuracy': accuracy,
    }, 'models/transformer_model.pt')
    
    print(f"   模型已保存: models/transformer_model.pt")
    
    return model, accuracy

if __name__ == '__main__':
    import sys
    os.makedirs('models', exist_ok=True)
    
    code = sys.argv[1] if len(sys.argv) > 1 else 'sz301308'
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    
    train_transformer(code, epochs)
