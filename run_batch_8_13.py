#!/usr/bin/env python3
"""批量回测批次8-13 (程序员B)"""
import sys, os, json, warnings, logging
warnings.filterwarnings('ignore')
logging.disable(logging.CRITICAL)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from backtest_multi_agent import MultiAgentBacktest

# 从 batch_plan 读取批次8-13
with open('memory/batch_plan_20260524.json') as f:
    plan = json.load(f)

def to_hq_symbol(symbol):
    """000/300 -> .SZ, 600/601/603/688 -> .SH"""
    if symbol.startswith(('000', '001', '002', '003', '300', '301')):
        return f'{symbol}.SZ'
    elif symbol.startswith(('600', '601', '603', '605', '688')):
        return f'{symbol}.SH'
    else:
        return f'{symbol}.SZ'  # 默认SZ

batches = [8, 9, 10, 11, 12, 13]
batch_stocks = {}
for b in plan['batches']:
    if b['batch_id'] in batches:
        batch_stocks[b['batch_id']] = [to_hq_symbol(s['symbol']) for s in b['stocks']]

print(f'🤖 程序员B - 批次8-13 P4回测')
print(f'共 {sum(len(v) for v in batch_stocks.values())} 只股票\n')

bt = MultiAgentBacktest()
all_results = []
output_file = 'memory/batch_results_b.json'

# 如果已有结果文件，加载旧数据（断点续跑）
done_symbols = set()
if os.path.exists(output_file):
    try:
        with open(output_file) as f:
            existing = json.load(f)
        done_symbols = {r['s'] for r in existing}
        print(f'已有 {len(existing)} 条结果，断点续跑\n')
    except:
        pass

for batch_id in sorted(batch_stocks.keys()):
    stocks = batch_stocks[batch_id]
    print(f'\n{'='*60}')
    print(f'📦 批次 {batch_id}: {len(stocks)}只')
    print(f'{'='*60}')
    
    batch_results = []
    for i, symbol in enumerate(stocks):
        name = [s['name'] for b in plan['batches'] if b['batch_id']==batch_id for s in b['stocks'] if to_hq_symbol(s['symbol'])==symbol][0]
        
        if symbol in done_symbols:
            print(f'  [跳过] {i+1:2d}/{len(stocks)} {symbol} ({name}) - 已有结果')
            continue
        
        print(f'  [回测] {i+1:2d}/{len(stocks)} {symbol} ({name})...', end='', flush=True)
        try:
            r = bt.run_one(symbol)
            # 添加名称、批次、行业
            sector = [s['sector'] for b in plan['batches'] if b['batch_id']==batch_id for s in b['stocks'] if to_hq_symbol(s['symbol'])==symbol][0]
            r['name'] = name
            r['batch'] = batch_id
            r['sector'] = sector
            batch_results.append(r)
            print(f' 收益率 {r["ret"]:+.2%} 交易{r["trades"]}次 B{r.get("signals",{}).get("BUY",0)}/S{r.get("signals",{}).get("SELL",0)}')
        except Exception as e:
            print(f' ❌ 出错: {e}')
            batch_results.append({'s': symbol, 'ret': 0, 'trades': 0, 'buys': 0, 'sells': 0, 'signals': {}, 'final': 100000, 'agent_details': [], 'error': str(e), 'name': name, 'batch': batch_id, 'sector': sector})
    
    # 每批次追加保存 - 重新读取文件确保不丢失
    try:
        with open(output_file) as f:
            existing = json.load(f)
    except:
        existing = []
    existing_symbols = {r['s'] for r in existing}
    # 只加入新股票的结果
    for r in batch_results:
        if r['s'] not in existing_symbols:
            existing.append(r)
            existing_symbols.add(r['s'])
    with open(output_file, 'w') as f:
        json.dump(existing, f, indent=2, ensure_ascii=False, default=str)
    print(f'  💾 批次{batch_id}已保存到 {output_file} (总{len(existing)}条)')
    
    # 批次统计
    if batch_results:
        avg_ret = sum(r['ret'] for r in batch_results) / len(batch_results)
        wins = sum(1 for r in batch_results if r['ret'] > 0)
        active = sum(1 for r in batch_results if r['trades'] > 0)
        print(f'  📊 批次{batch_id}: 平均 {avg_ret:+.2%} | 正收益 {wins}/{len(batch_results)} | 有交易 {active}/{len(batch_results)}')

# 最终汇总
print(f'\n\n{'='*60}')
print(f'📊 最终汇总 (批次8-13)')
print(f'{'='*60}')

# 重读所有结果
with open(output_file) as f:
    all_results = json.load(f)

valid = [r for r in all_results if r.get('error') is None]
errors = [r for r in all_results if r.get('error') is not None]

avg_ret = sum(r['ret'] for r in valid) / len(valid) if valid else 0
wins = sum(1 for r in valid if r['ret'] > 0)
active = sum(1 for r in valid if r['trades'] > 0)
total_signals = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
for r in valid:
    for k, v in r.get('signals', {}).items():
        total_signals[k] = total_signals.get(k, 0) + v

print(f'总股票数: {len(all_results)} (成功{len(valid)}/失败{len(errors)})')
print(f'平均收益: {avg_ret:+.2%}')
print(f'正收益: {wins}/{len(valid)} ({wins/len(valid):.0%})')
print(f'有交易: {active}/{len(valid)}')
print(f'总信号: B{total_signals.get("BUY",0)} S{total_signals.get("SELL",0)} H{total_signals.get("HOLD",0)}')

# Top 10 & Bottom 10
print(f'\n🏆 Top 10:')
valid_sorted = sorted(valid, key=lambda x: x['ret'], reverse=True)
for r in valid_sorted[:10]:
    icon = '📈' if r['ret'] > 0.05 else '🟢' if r['ret'] > 0 else '➡️'
    print(f'  {icon} {r["s"]:14s} {r.get("name",""):8s} 批次{r.get("batch",""):2d} {r["ret"]:+.2%} 交易{r["trades"]:2d}次')

print(f'\n💀 Bottom 10:')
for r in valid_sorted[-10:]:
    icon = '🔴' if r['ret'] < -0.05 else '🟡' if r['ret'] < 0 else '➡️'
    print(f'  {icon} {r["s"]:14s} {r.get("name",""):8s} 批次{r.get("batch",""):2d} {r["ret"]:+.2%} 交易{r["trades"]:2d}次')

# 按行业汇总
print(f'\n🏭 行业汇总:')
sector_stats = {}
for r in valid:
    sect = r.get('sector', '') or '其他'
    if sect not in sector_stats:
        sector_stats[sect] = {'ret': [], 'count': 0}
    sector_stats[sect]['ret'].append(r['ret'])
    sector_stats[sect]['count'] += 1

for sect, stats in sorted(sector_stats.items(), key=lambda x: sum(x[1]['ret'])/len(x[1]['ret']), reverse=True):
    avg = sum(stats['ret']) / len(stats['ret'])
    print(f'  {sect:12s} {stats["count"]:2d}只  平均{avg:+.2%}')

# 按批次汇总
print(f'\n📦 按批次汇总:')
batch_stats = {}
for r in valid:
    bid = r.get('batch', '?')
    if bid not in batch_stats:
        batch_stats[bid] = {'ret': [], 'count': 0}
    batch_stats[bid]['ret'].append(r['ret'])
    batch_stats[bid]['count'] += 1

for bid in sorted(batch_stats.keys()):
    avg = sum(batch_stats[bid]['ret']) / len(batch_stats[bid]['ret'])
    wins_b = sum(1 for r in batch_stats[bid]['ret'] if r > 0)
    print(f'  批次{bid}: {batch_stats[bid]["count"]}只  平均{avg:+.2%}  正收益{wins_b}/{batch_stats[bid]["count"]}')

print(f'\n✅ 全部完成! 结果保存至 {output_file}')
