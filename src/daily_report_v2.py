#!/usr/bin/env python3
"""
每日报告生成器 v2
- 完整持仓分析
- 交易建议
- 市场情绪
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import json
import urllib.request
from datetime import datetime

def get_quote(code):
    try:
        url = f"https://qt.gtimg.cn/q={code}"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = r.read().decode('gbk')
            parts = data.split('~')
            return {
                'name': parts[1],
                'price': float(parts[3]),
                'change': float(parts[32]),
                'high': float(parts[33]),
                'low': float(parts[34]),
                'pe': float(parts[39]) if parts[39] else 0,
            }
    except:
        return None

print("="*70)
print("📊 每日量化报告 v2")
print(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*70)

# 加载数据
try:
    with open('simulated_account.json', 'r') as f:
        account = json.load(f)
except:
    account = None

try:
    with open('expanded_stock_pool.json', 'r') as f:
        pool = json.load(f)
except:
    pool = None

# 1. 账户状态
print("\n💰 账户状态")
print("-"*70)

if account:
    acc = account['account']
    print(f"本金: ¥{acc['initial_capital']:,.0f}")
    print(f"现金: ¥{acc['cash']:,.0f}")
    
    total_value = acc['cash']
    
    if account['positions']:
        print(f"\n持仓明细:")
        for code, pos in account['positions'].items():
            q = get_quote(code)
            if q:
                current = q['price']
                profit = (current - pos['cost_price']) * pos['shares']
                profit_pct = (current / pos['cost_price'] - 1) * 100
                total_value += current * pos['shares']
                
                # 止损止盈
                stop_loss = pos['cost_price'] * 0.95
                stop_profit = pos['cost_price'] * 1.08
                
                # 状态
                if current <= stop_loss:
                    status = "🔴 触发止损"
                elif current >= stop_profit:
                    status = "🟢 达到止盈"
                elif profit_pct > 3:
                    status = "🟡 强势"
                elif profit_pct > 0:
                    status = "🔵 盈利"
                else:
                    status = "⚪ 亏损"
                
                print(f"  {pos['name']}: {pos['shares']}股 @ ¥{pos['cost_price']:.2f} → ¥{current:.2f}")
                print(f"    盈亏: {profit:+,.0f} ({profit_pct:+.2f}%) | {status}")
                print(f"    止损: ¥{stop_loss:.2f} | 止盈: ¥{stop_profit:.2f}")
    
    profit = total_value - acc['initial_capital']
    profit_pct = profit / acc['initial_capital'] * 100
    
    print(f"\n总资产: ¥{total_value:,.0f}")
    print(f"总盈亏: {profit:+,.0f} ({profit_pct:+.2f}%)")

# 2. 市场快览
print("\n📈 市场快览")
print("-"*70)

market_codes = [
    ('sh000001', '上证指数'),
    ('sz399001', '深证成指'),
    ('sz399006', '创业板指'),
]

for code, name in market_codes:
    q = get_quote(code)
    if q:
        signal = "📈" if q['change'] > 0 else "📉"
        print(f"  {name}: {q['price']:.2f} ({q['change']:+.2f}%) {signal}")

# 3. 关注股票
print("\n🎯 今日关注")
print("-"*70)

if pool:
    watchlist = []
    for sector, stocks in pool['stock_pool'].items():
        watchlist.extend(stocks[:3])
    
    # 计算上涨概率
    analyzed = []
    for s in watchlist[:10]:
        q = get_quote(s['code'])
        if q:
            # 简单评分
            score = 50
            if q['change'] > 2:
                score += 20
            elif q['change'] > 0:
                score += 10
            elif q['change'] < -2:
                score -= 20
            
            if q['pe'] > 0 and q['pe'] < 30:
                score += 10
            elif q['pe'] > 50:
                score -= 10
            
            analyzed.append({
                'code': s['code'],
                'name': s['name'],
                'price': q['price'],
                'change': q['change'],
                'score': min(85, max(30, score)),
            })
    
    analyzed.sort(key=lambda x: x['score'], reverse=True)
    
    for i, s in enumerate(analyzed[:5], 1):
        signal = "✅" if s['score'] >= 60 else "📊"
        print(f"  {i}. {s['name']}: ¥{s['price']:.2f} ({s['change']:+.2f}%) 评分:{s['score']} {signal}")

# 4. 交易建议
print("\n💡 交易建议")
print("-"*70)

if account and account['positions']:
    actions = []
    for code, pos in account['positions'].items():
        q = get_quote(code)
        if q:
            profit_pct = (q['price'] / pos['cost_price'] - 1) * 100
            stop_loss = pos['cost_price'] * 0.95
            stop_profit = pos['cost_price'] * 1.08
            
            if q['price'] <= stop_loss:
                actions.append(f"  ⚠️ {pos['name']}: 触发止损，建议卖出")
            elif q['price'] >= stop_profit:
                actions.append(f"  ✅ {pos['name']}: 达到止盈，考虑卖出")
            else:
                actions.append(f"  📊 {pos['name']}: 持有观望")
    
    if actions:
        for a in actions:
            print(a)
    else:
        print("  📊 暂无持仓")
else:
    print("  📊 暂无持仓")

# 5. 风险提示
print("\n⚠️ 风险提示")
print("-"*70)
print("  • 本报告仅供参考，不构成投资建议")
print("  • 股市有风险，投资需谨慎")
print("  • 建议结合多方面因素综合判断")

print("\n" + "="*70)
print("✅ 报告生成完成")
print("="*70)
