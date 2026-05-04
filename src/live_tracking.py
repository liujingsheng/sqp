#!/usr/bin/env python3
"""
Phase 8.3: 实盘跟踪系统
- 持仓监控
- 止损止盈检查
- 动态调仓
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import json
import urllib.request
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("📊 Phase 8.3: 实盘跟踪系统")
print("="*70)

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
            }
    except:
        return None

def check_stop_loss(pos, current_price):
    """检查止损"""
    stop_loss = pos['cost_price'] * (1 - 0.05)
    if current_price <= stop_loss:
        return True, stop_loss, "触发止损"
    return False, stop_loss, None

def check_stop_profit(pos, current_price):
    """检查止盈"""
    stop_profit = pos['cost_price'] * (1 + 0.08)
    if current_price >= stop_profit:
        return True, stop_profit, "达到止盈"
    return False, stop_profit, None

def calculate_position_score(code, quote, factors):
    """计算机器得分"""
    score = 50
    
    if factors:
        if factors.get('rsi', 50) < 30:
            score += 15  # 超卖
        elif factors.get('rsi', 50) > 70:
            score -= 10  # 超买
        
        if factors.get('macd', 0) > 0:
            score += 10  # MACD金叉
        
        if factors.get('momentum_5d', 0) > 0.05:
            score += 10  # 强势动量
        
        if factors.get('news_sentiment', 0) > 0:
            score += 10  # 正面情绪
    
    return min(90, max(30, score))

def main():
    # 加载账户
    try:
        with open('simulated_account.json', 'r') as f:
            account = json.load(f)
    except:
        print("❌ 无模拟账户数据")
        return
    
    print(f"\n📊 账户概览")
    print("-"*70)
    print(f"本金: ¥{account['account']['initial_capital']:,.0f}")
    print(f"总资产: ¥{account['account']['total_value']:,.0f}")
    print(f"盈亏: {account['account']['profit_pct']:+.2f}%")
    
    # 加载因子
    try:
        with open('expanded_factors.json', 'r') as f:
            factors_data = json.load(f)
            factors_map = {f['code']: f['factors'] for f in factors_data.get('stocks', [])}
    except:
        factors_map = {}
    
    # 检查持仓
    print(f"\n📋 持仓检查")
    print("-"*70)
    
    actions = []
    
    for code, pos in account['positions'].items():
        quote = get_quote(code)
        if not quote:
            continue
        
        current_price = quote['price']
        cost_price = pos['cost_price']
        profit_pct = (current_price / cost_price - 1) * 100
        profit = (current_price - cost_price) * pos['shares']
        
        # 检查止损
        hit_stop_loss, stop_loss, loss_reason = check_stop_loss(pos, current_price)
        
        # 检查止盈
        hit_stop_profit, stop_profit, profit_reason = check_stop_profit(pos, current_price)
        
        # 机器得分
        factors = factors_map.get(code, {})
        machine_score = calculate_position_score(code, quote, factors)
        
        # 状态
        if hit_stop_loss:
            status = "🔴 止损"
            actions.append({'action': 'SELL', 'code': code, 'reason': loss_reason})
        elif hit_stop_profit:
            status = "🟢 止盈"
            actions.append({'action': 'SELL', 'code': code, 'reason': profit_reason})
        elif profit_pct > 3:
            status = "🟡 强势"
        elif profit_pct > 0:
            status = "🔵 盈利"
        else:
            status = "⚪ 亏损"
        
        print(f"\n{pos['name']} ({code})")
        print(f"  现价: ¥{current_price:.2f} ({quote['change']:+.2f}%)")
        print(f"  成本: ¥{cost_price:.2f}")
        print(f"  盈亏: {profit:+.0f} ({profit_pct:+.2f}%)")
        print(f"  止损位: ¥{stop_loss:.2f} | 止盈位: ¥{stop_profit:.2f}")
        print(f"  机器得分: {machine_score:.0f}/100")
        print(f"  状态: {status}")
    
    # 执行交易
    print(f"\n📋 交易建议")
    print("-"*70)
    
    if actions:
        for a in actions:
            print(f"  ⚠️ 建议卖出 {a['code']}: {a['reason']}")
    else:
        print("  📊 持有观望，无需调仓")
    
    # 更新账户
    total_value = account['account']['initial_capital']
    cash = account['account']['cash']
    
    for code, pos in account['positions'].items():
        quote = get_quote(code)
        if quote:
            pos_value = quote['price'] * pos['shares']
            total_value += pos_value
    
    profit = total_value - account['account']['initial_capital']
    profit_pct = profit / account['account']['initial_capital'] * 100
    
    account['account']['total_value'] = total_value
    account['account']['profit'] = profit
    account['account']['profit_pct'] = profit_pct
    account['update_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # 保存
    with open('simulated_account.json', 'w') as f:
        json.dump(account, f, ensure_ascii=False, indent=2)
    
    print(f"\n💰 账户更新")
    print("-"*70)
    print(f"总资产: ¥{total_value:,.0f}")
    print(f"盈亏: {profit:+,.0f} ({profit_pct:+.2f}%)")
    
    # 生成报告
    report = {
        'update_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'account': account['account'],
        'positions': account['positions'],
        'actions': actions,
    }
    
    with open('live_tracking_report.json', 'w') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print("\n✅ 跟踪完成，已保存到 live_tracking_report.json")

if __name__ == '__main__':
    main()
