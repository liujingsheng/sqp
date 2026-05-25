#!/usr/bin/env python3
"""程序员A: 批量回测批次1-7 (70只股票) P4回测"""
import sys, os, json, time, io
from pathlib import Path
from datetime import datetime

# suppress all the noise
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import warnings; warnings.filterwarnings('ignore')
import logging; logging.disable(logging.CRITICAL)

# redirect stdout to suppress torch/etc prints during import
_old_stdout = sys.stdout
sys.stdout = io.StringIO()
sys.path.insert(0, '.')
sys.path.insert(0, 'src')

# force CPU
import sequence_tower
sequence_tower.get_best_device = lambda: __import__('torch').device('cpu')

from backtest_multi_agent import MultiAgentBacktest
sys.stdout = _old_stdout

# Load batch plan
plan_path = Path('memory/batch_plan_20260524.json')
with open(plan_path) as f:
    plan = json.load(f)

# Collect stocks from batches 1-7
stocks = []
for batch in plan['batches']:
    if batch['batch_id'] in range(1, 8):
        for s in batch['stocks']:
            sym = s['symbol']
            code = sym
            # Format: if starts with 6, it's .SH; if starts with 0 or 3, it's .SZ
            if sym.startswith('6'):
                code = f'{sym}.SH'
            elif sym.startswith('0') or sym.startswith('3'):
                code = f'{sym}.SZ'
            stocks.append({
                'code': code,
                'name': s['name'],
                'sector': s.get('sector', ''),
                'batch_id': batch['batch_id']
            })

print(f'📊 程序员A: 批次1-7共 {len(stocks)} 只股票')
print(f'开始时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
print('=' * 60)

output_path = Path('memory/batch_results_a.json')

# Load existing results if any
existing_results = []
if output_path.exists():
    try:
        with open(output_path) as f:
            existing_results = json.load(f)
        existing_symbols = {r['s'] for r in existing_results}
        # Filter out already-done stocks
        stocks = [s for s in stocks if s['code'] not in existing_symbols]
        print(f'📥 加载已有结果: {len(existing_results)}只')
        print(f'📋 待执行: {len(stocks)}只\n')
    except:
        pass

bt = MultiAgentBacktest()
all_results = list(existing_results)

t0 = time.time()
batch_size = len(stocks)
completed = 0

for i, stk in enumerate(stocks):
    code = stk['code']
    name = stk['name']
    sector = stk['sector']
    batch_id = stk['batch_id']
    
    try:
        sys.stdout.write(f'[{i+1}/{batch_size}] B{batch_id} {code} {name}({sector}) ... ')
        sys.stdout.flush()
        t_start = time.time()
        r = bt.run_one(code)
        elapsed = time.time() - t_start
        
        r['name'] = name
        r['sector'] = sector
        r['batch_id'] = batch_id
        r['ret_pct'] = round(r['ret'] * 100, 2)
        # remove verbose agent_details
        r.pop('agent_details', None)
        
        all_results.append(r)
        completed += 1
        
        sign = '+' if r['ret'] > 0 else ''
        trades_str = f't={r["trades"]}'
        if r['trades'] > 0:
            buys = r.get('buys', 0)
            sells = r.get('sells', 0)
            trades_str = f't={r["trades"]}(B{buys}S{sells})'
        
        print(f'{elapsed:.0f}s → {sign}{r["ret"]:.2%} {trades_str}')
        
        # Save incrementally
        with open(output_path, 'w') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
            
    except Exception as e:
        print(f'❌ {str(e)[:100]}')
        r = {'s': code, 'name': name, 'sector': sector, 'batch_id': batch_id,
             'ret': 0, 'trades': 0, 'buys': 0, 'sells': 0, 'signals': {}, 'final': 100000,
             'error': str(e)[:200]}
        all_results.append(r)
        with open(output_path, 'w') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

total_time = time.time() - t0
print(f'\n{"="*60}')
print(f'✅ 完成! {completed}/{batch_size}只 | {total_time:.0f}s总耗时 | {total_time/max(completed,1):.0f}s/只')
print(f'结果已保存到: {output_path}')

# Quick summary
sorted_results = sorted([r for r in all_results if 'error' not in r], key=lambda x: x['ret'], reverse=True)
wins = [r for r in sorted_results if r['ret'] > 0.005]
losses = [r for r in sorted_results if r['ret'] < -0.005]
flat = [r for r in sorted_results if abs(r['ret']) <= 0.005]
active = [r for r in sorted_results if r.get('trades', 0) > 0]

avg_ret = sum(r['ret'] for r in sorted_results) / max(len(sorted_results), 1)
print(f'\n📊 批次1-7汇总:')
print(f'  平均收益: {avg_ret:+.2%}')
print(f'  赚钱(>+0.5%): {len(wins)}/{len(sorted_results)} ({len(wins)/max(len(sorted_results),1)*100:.0f}%)')
print(f'  亏钱(<-0.5%): {len(losses)}/{len(sorted_results)}')
print(f'  持平:         {len(flat)}/{len(sorted_results)}')
print(f'  有交易:       {len(active)}/{len(sorted_results)}')

print(f'\n📈 Top 5:')
for r in sorted_results[:5]:
    name = r.get('name', ''); sector = r.get('sector', '')
    print(f'  {r["ret"]:+.2%} {r["s"]:12s} {name:8s} [{sector}] t={r.get("trades",0)}')

print(f'\n📉 Bottom 5:')
for r in sorted_results[-5:]:
    name = r.get('name', ''); sector = r.get('sector', '')
    print(f'  {r["ret"]:+.2%} {r["s"]:12s} {name:8s} [{sector}] t={r.get("trades",0)}')

# Sector analysis
from collections import defaultdict
sector_stats = defaultdict(list)
for r in sorted_results:
    sec = r.get('sector', '其他')
    srm = r.get('sector', '其他')
    sector_stats[srm].append(r['ret'])

print(f'\n🏭 行业表现:')
for sec in sorted(sector_stats, key=lambda s: sum(sector_stats[s])/len(sector_stats[s]), reverse=True):
    vals = sector_stats[sec]
    avg = sum(vals)/len(vals)
    wins_in_sec = sum(1 for v in vals if v > 0.005)
    print(f'  {sec:12s} avg={avg:+.2%} 胜率={wins_in_sec}/{len(vals)} ({wins_in_sec/len(vals)*100:.0f}%)')
