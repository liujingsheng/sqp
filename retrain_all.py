#!/usr/bin/env python3
"""
全量重训所有股票 Sequence + Transformer 模型 (360日数据)
用法: python3 retrain_all.py [--quick]
  --quick  快速模式: 减少epochs (seq=30, trans=20) 适合全量128只
  默认:     完整训练 (seq=80, trans=50) 适合20只核心
"""
import sys, os, warnings, time, json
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
QUICK = '--quick' in sys.argv

# 从 stock_pool.json 加载全量股票
def load_stock_pool():
    pool_file = Path(__file__).parent / 'stock_pool.json'
    if pool_file.exists():
        with open(pool_file) as f:
            pool = json.load(f)
        codes = []
        for s in pool.get('watchlist', []):
            code = s.get('symbol', s) if isinstance(s, dict) else s
            code = str(code).replace('.SH', '').replace('.SZ', '')
            if code.isdigit() and len(code) == 6:
                codes.append(code)
        return codes
    # fallback: 扫描 models/ 下已有模型
    codes = set()
    for f in MODEL_DIR.glob('*_sequence.pth'):
        code = f.name.replace('_sequence.pth', '')
        if code.isdigit() and len(code) == 6:
            codes.add(code)
    return sorted(codes)

def get_symbol(code):
    return code + ('.SH' if code.startswith('6') or code.startswith('688') else '.SZ')

def main():
    codes = load_stock_pool()
    if not codes:
        print('未找到股票')
        return

    seq_epochs = 50 if QUICK else 200  # 增强: 80→200轮
    trans_epochs = 30 if QUICK else 100  # 增强: 50→100轮
    mode = '快速' if QUICK else '增强(128隐层/60特征/8头注意力/200轮)'

    print(f'全量重训 {len(codes)} 只股票 ({mode}: seq={seq_epochs}ep trans={trans_epochs}ep)')
    loader = DataLoader(cache_dir='data')
    t_total = time.time()
    ok = fail = skip = 0

    for i, code in enumerate(codes):
        symbol = get_symbol(code)
        elapsed = time.time() - t_total
        eta = (elapsed / max(i, 1)) * (len(codes) - i) if i > 0 else 0
        print(f'[{i+1}/{len(codes)}] {code} ({symbol})  ETA:{eta/60:.0f}min ...', end=' ', flush=True)

        try:
            df = loader.load_price_data(symbol, days=720)  # 增强: 360→720天数据
            if df is None or len(df) < 120:
                print('SKIP 数据不足')
                skip += 1
                continue

            close = df['close'].values.astype(np.float64)
            labels = np.zeros(len(df), dtype=np.float32)
            for j in range(len(df) - 5):
                labels[j] = 1.0 if close[j+5] > close[j] else 0.0
            df['label_up_5d'] = labels

            # Sequence (增强: 128隐层/60特征/8头注意力)
            t0 = time.time()
            seq = SequenceTower(sequence_length=60, forecast_horizon=1,
                              hidden_size=128, num_layers=2, feature_size=60,
                              n_attention_heads=8)  # 增强配置
            seq.train(df, epochs=seq_epochs, batch_size=32, learning_rate=0.0003)
            seq.save(str(MODEL_DIR / f'{code}_sequence.pth'))
            t_seq = time.time() - t0

            # Transformer (增强: 128隐层/8头注意力)
            t0 = time.time()
            trans = TransformerTowerPyTorch(
                d_model=128, num_heads=8, num_layers=3,  # 增强: 64→128, 4→8头
                d_ff=512, dropout=0.1,  # 增强: 256→512
                sequence_length=60, forecast_horizon=5, feature_size=60  # 增强: 48→60特征
            )
            trans.train_model(df, epochs=trans_epochs, batch_size=32, learning_rate=0.001)
            trans.save(str(MODEL_DIR / f'transformer_pytorch_{code}.pth'))
            t_trans = time.time() - t0

            print(f'OK Seq:{t_seq:.0f}s Trans:{t_trans:.0f}s')
            ok += 1
        except Exception as e:
            print(f'FAIL: {e}')
            fail += 1

    print(f'\n重训完成! {time.time()-t_total:.0f}s 成功:{ok} 失败:{fail} 跳过:{skip}')

if __name__ == '__main__':
    main()
