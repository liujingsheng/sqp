#!/usr/bin/env python3
"""
重训20只股票 — 参数匹配旧模型
关键差异: epochs 60, lr 0.0003, 更长训练更慢学习
"""
import sys, os, warnings, time
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

import numpy as np
from pathlib import Path
from data_loader import DataLoader
from sequence_tower import SequenceTower
from transformer_tower_pytorch import TransformerTowerPyTorch, get_best_device

MODEL_DIR = Path(__file__).parent / 'models'

STOCKS = [
    '600519', '002415', '600547', '600489', '688981',
    '000858', '000333', '601318', '600028', '600436',
    '600161', '600582', '600048', '600570', '600600',
    '600690', '002507', '000729', '002714', '002475'
]

def get_symbol(code):
    return code + ('.SH' if code.startswith('6') else '.SZ')

def main():
    loader = DataLoader(cache_dir='data')
    t_total = time.time()
    
    for i, code in enumerate(STOCKS):
        symbol = get_symbol(code)
        sys.stdout.write(f'[{i+1}/20] {code} ...')
        sys.stdout.flush()
        
        try:
            df = loader.load_price_data(symbol, days=500)  # 训练需要更多数据，保留500天
            if df is None or len(df) < 200:
                print(' SKIP')
                continue
            
            close = df['close'].values.astype(np.float64)
            labels = np.zeros(len(df), dtype=np.float32)
            for j in range(len(df) - 5):
                labels[j] = 1.0 if close[j+5] > close[j] else 0.0
            df['label_up_5d'] = labels
            
            # Seq: V5原版参数 epochs=80, lr=0.0003
            t0 = time.time()
            seq = SequenceTower(sequence_length=60, forecast_horizon=1, feature_size=48)
            seq.train(df, epochs=80, batch_size=32, learning_rate=0.0003)
            seq.save(str(MODEL_DIR / f'{code}_sequence.pth'))
            t_seq = time.time() - t0
            
            # Trans: V5原版参数 epochs=50, lr=0.001
            t0 = time.time()
            trans = TransformerTowerPyTorch(
                d_model=64, num_heads=4, num_layers=3,
                d_ff=256, dropout=0.1,
                sequence_length=60, forecast_horizon=5, feature_size=48
            )
            trans.train_model(df, epochs=50, batch_size=32, learning_rate=0.001)
            trans.save(str(MODEL_DIR / f'transformer_pytorch_{code}.pth'))
            t_trans = time.time() - t0
            
            print(f' OK Seq:{t_seq:.0f}s Trans:{t_trans:.0f}s')
        except Exception as e:
            print(f' FAIL: {e}')
    
    print(f'\n重训完成! {time.time()-t_total:.0f}s')

if __name__ == '__main__':
    main()
