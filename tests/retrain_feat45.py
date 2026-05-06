#!/usr/bin/env python3
"""
批量重训 — feature_size 35→45, 精选池27只全部重训
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import torch
from pathlib import Path
from datetime import datetime
import json, time, sqlite3

from core.data_pipeline import DataPipeline
from src.sequence_tower import SequenceTower

def retrain_stock(code, exchange, name):
    symbol = f'{code}.{exchange}'
    pipe = DataPipeline()
    df = pipe.full_pipeline(symbol, days=500, add_context=True)
    if df is None or len(df) < 200:
        return None

    # 使用 45 维特征的新模型
    tower = SequenceTower(feature_size=45, hidden_size=64, num_layers=2)
    
    try:
        tower.train(df, epochs=100, batch_size=32, learning_rate=0.001)
    except Exception as e:
        print(f'  训练失败: {e}')
        return None
    
    # 模型已保存到 tower.save()
    # 验证
    close = df['close'].values
    test_start = len(df) - 60
    wins, total = 0, 0
    sell_wins, sell_total = 0, 0
    
    for end in range(test_start, len(df) - 5, 5):
        train_df = df.iloc[:end].reset_index(drop=True)
        try:
            p, c = tower.predict(train_df)
            cp = float(train_df['close'].values[-1])
            pred_ret = (float(p[-1]) - cp) / cp
            sig = 'BUY' if pred_ret > 0.02 and c >= 0.5 else ('SELL' if pred_ret < -0.02 and c >= 0.5 else 'HOLD')
            future_idx = min(end + 5, len(df) - 1)
            actual = (df['close'].values[future_idx] - cp) / cp
            hit = (pred_ret > 0 and actual > 0) or (pred_ret < 0 and actual < 0)
            if sig == 'BUY': total += 1; wins += 1 if hit else 0
            elif sig == 'SELL': sell_total += 1; sell_wins += 1 if hit else 0
        except: continue
    
    wr = wins / total if total > 0 else 0
    sell_wr = sell_wins / sell_total if sell_total > 0 else 0
    return {'code': code, 'name': name,
            'buy': f'{wins}/{total}', 'buy_wr': wr,
            'sell': f'{sell_wins}/{sell_total}', 'sell_wr': sell_wr,
            'epochs': 0}


if __name__ == '__main__':
    db = sqlite3.connect('data/quant.db')
    db.row_factory = sqlite3.Row
    cur = db.execute('SELECT code, name FROM stocks WHERE is_active = 1 ORDER BY code')
    stocks = [(row['code'], row['name']) for row in cur.fetchall()]
    db.close()

    print(f'🚀 批量重训 {len(stocks)} 只 (feature_size: 35→45)')
    print()

    results = []
    start = time.time()
    for i, (code, name) in enumerate(stocks):
        clean = code.replace('SH','').replace('SZ','').replace('BJ','').replace('HK','')
        exchange = 'SH' if (code.startswith(('SH','6')) or (clean.startswith('6') and len(clean)==6)) else 'SZ'
        if clean.startswith('688'): exchange = 'SH'

        print(f'[{i+1}/{len(stocks)}] {name} ({clean}.{exchange})... ', end='', flush=True)
        try:
            r = retrain_stock(clean, exchange, name)
            if r:
                results.append(r)
                print(f'BUY={r["buy"]}({r["buy_wr"]:.0%}) SELL={r["sell"]}({r["sell_wr"]:.0%})')
            else:
                print(f'❌ 训练失败')
        except Exception as e:
            print(f'❌ {str(e)[:50]}')

    elapsed = time.time() - start
    print(f'\n{"="*55}')
    print(f'🏆 重训完成 | {len(results)}/{len(stocks)} 只 | 耗时 {elapsed:.0f}s')
    print(f'{"="*55}')
    
    if results:
        avg_buy_wr = np.mean([r['buy_wr'] for r in results])
        avg_sell_wr = np.mean([r['sell_wr'] for r in results])
        print(f'\n📊 回测结果:')
        print(f'  BUY平均胜率: {avg_buy_wr:.1%}')
        print(f'  SELL平均胜率: {avg_sell_wr:.1%}')
        print(f'\n高胜率TOP:')
        for r in sorted(results, key=lambda x: -x['buy_wr'])[:10]:
            if r['buy'] != '无信号':
                print(f'  {r["name"]:>8s}: BUY={r["buy"]}({r["buy_wr"]:.0%}) SELL={r["sell"]}({r["sell_wr"]:.0%})')
