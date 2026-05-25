#!/usr/bin/env python3
"""批量回测128只股票，筛选正收益"""
import sys, os, json, time
sys.path.insert(0,'.'); sys.path.insert(0,'src')
import sequence_tower; sequence_tower.get_best_device = lambda: __import__('torch').device('cpu')
import warnings, logging; warnings.filterwarnings('ignore'); logging.disable(logging.CRITICAL)

from backtest_multi_agent import MultiAgentBacktest
from pathlib import Path

with open('stock_pool.json') as f:
    pool = json.load(f)
all_stocks = [s['symbol'] for s in pool['watchlist']]

MODEL_DIR = Path('models')
valid = []
for sym in all_stocks:
    code = sym.replace('.SH','').replace('.SZ','')
    if not (MODEL_DIR / f'{code}_sequence.pth').exists():
        continue
    if not (MODEL_DIR / f'transformer_pytorch_{code}.pth').exists():
        continue
    valid.append(sym)

print(f'有效股票: {len(valid)}只', flush=True)

bt = MultiAgentBacktest()
results = []
t0 = time.time()
for i, s in enumerate(valid):
    try:
        r = bt.run_one(s)
        results.append(r)
        if r['trades'] > 0 or r['ret'] != 0:
            print(f'{i+1:3d}/{len(valid)} {s:12s} {r["ret"]:+.2%} t={r["trades"]:2d}', flush=True)
    except Exception as e:
        print(f'{i+1:3d} {s:12s} ERR: {str(e)[:80]}', flush=True)
        results.append({'s': s, 'ret': 0, 'trades': 0})

total = sum(r['ret'] for r in results)
wins = [r for r in results if r['ret'] > 0.005]
losses = [r for r in results if r['ret'] < -0.005]
flat = [r for r in results if abs(r['ret']) <= 0.005]

elapsed = time.time()-t0
print(f'\n{"="*60}')
print(f'{len(results)}只 | {elapsed:.0f}s | 平均{total/len(results):+.2%}')
print(f'赚钱(>0.5%): {len(wins)}只 ({len(wins)/len(results)*100:.0f}%)')
print(f'亏钱(<-0.5%): {len(losses)}只')
print(f'持平: {len(flat)}只')

print(f'\n📈 正收益 ({len(wins)}只):')
for r in sorted(wins, key=lambda x: x['ret'], reverse=True):
    print(f'  {r["ret"]:+.2%} {r["s"]:12s} t={r["trades"]}')

# 导出
win_symbols = [r['s'] for r in sorted(wins, key=lambda x: x['ret'], reverse=True)]
with open('data/positive_stocks.json', 'w') as f:
    json.dump(win_symbols, f, ensure_ascii=False, indent=2)
print(f'\n✅ 正收益列表 → data/positive_stocks.json')

# 也导出完整结果
full = [{k: v for k, v in r.items() if k != 'agent_details'} for r in sorted(results, key=lambda x: x['ret'], reverse=True)]
with open('data/batch_backtest_results.json', 'w') as f:
    json.dump(full, f, ensure_ascii=False, indent=2)
print(f'✅ 完整结果 → data/batch_backtest_results.json')
