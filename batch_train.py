#!/usr/bin/env python3
"""
批量训练所有股票池
"""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from src.predictor import StockPredictor

# 加载股票池
with open('stock_pool.json') as f:
    pool_data = json.load(f)

stocks = pool_data.get('watchlist', pool_data if isinstance(pool_data, list) else [])
print(f"📦 股票池共 {len(stocks)} 只股票")

predictor = StockPredictor()

# 已训练模型
trained = set()
for f in os.listdir('models'):
    if f.endswith('_sequence.pth'):
        trained.add(f.replace('_sequence.pth', ''))

success = 0
failed = 0
skipped = 0

for i, stock in enumerate(stocks, 1):
    name = stock.get('name', stock) if isinstance(stock, dict) else stock
    symbol = stock.get('symbol', stock) if isinstance(stock, dict) else stock
    
    # 标准化代码
    code = symbol.upper().strip()
    for suf in ['.SZ', '.SH', '.HK']:
        if code.endswith(suf):
            code = code[:-3]
            break
    
    # SZ/SH前缀处理
    exchange = 'SH' if code.startswith('SH') else 'SZ' if code.startswith('SZ') else ''
    if exchange:
        code = code[2:]
    else:
        exchange = 'SZ' if code.startswith(('0', '3', '2')) else 'SH'
    
    model_name = f'{code}_{exchange}_sequence'
    full_symbol = f'{code}.{exchange}'
    
    if model_name in trained:
        print(f"  [{i}/{len(stocks)}] ⏭️ {name} ({full_symbol}) 已训练，跳过")
        skipped += 1
        continue
    
    print(f"  [{i}/{len(stocks)}] 🏋️ 训练 {name} ({full_symbol})...", end='', flush=True)
    start = time.time()
    
    try:
        price_df = predictor.data_loader.load_price_data(full_symbol, days=365)
        price_df['symbol'] = full_symbol
        
        # LSTM训练
        predictor.sequence_tower.train(price_df, epochs=80)
        predictor.sequence_tower.save(Path('models') / f'{model_name}.pth')
        
        # Transformer训练（非必有）
        try:
            predictor.transformer_tower.train(price_df, epochs=60)
            predictor.transformer_tower.save()
        except:
            pass
        
        elapsed = time.time() - start
        print(f" ✅ {elapsed:.0f}s")
        success += 1
    except Exception as e:
        elapsed = time.time() - start
        print(f" ❌ {elapsed:.0f}s ({str(e)[:50]})")
        failed += 1

print(f"\n🎯 批量完成！成功{success}，失败{failed}，跳过{skipped}")
