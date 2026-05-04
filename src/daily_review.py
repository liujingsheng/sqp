#!/usr/bin/env python3
"""
每日复盘报告生成器
- 持仓分析
- 市场情绪
- 明日策略
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import json
import urllib.request
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def get_quote(code):
    """获取实时行情"""
    try:
        url = f"https://qt.gtimg.cn/q={code}"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = r.read().decode('gbk')
            parts = data.split('~')
            return {
                'name': parts[1],
                'price': float(parts[3]),
                'change_pct': float(parts[32]),
                'volume': float(parts[6]),
                'high': float(parts[33]),
                'low': float(parts[34]),
                'open': float(parts[5]),
                'prev_close': float(parts[4])
            }
    except Exception as e:
        return None

def get_index_quote(code='sh000001'):
    """获取指数行情"""
    return get_quote(code)

def generate_review_report():
    """生成复盘报告"""
    
    print("="*70)
    print("📊 股票量化预测系统 - 今日复盘报告")
    print(f"报告时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # 读取持仓
    with open('simulated_account.json', 'r', encoding='utf-8') as f:
        account = json.load(f)
    
    positions = account.get('positions', {})
    
    # 获取大盘
    print("\n🌏 大盘指数:")
    print("-"*70)
    sh = get_index_quote('sh000001')
    sz = get_index_quote('sz399001')
    cy = get_index_quote('sz399006')
    
    if sh:
        print(f"上证指数：{sh['price']:.2f}  ({sh['change_pct']:+.2f}%)")
    if sz:
        print(f"深证成指：{sz['price']:.2f}  ({sz['change_pct']:+.2f}%)")
    if cy:
        print(f"创业板指：{cy['price']:.2f}  ({cy['change_pct']:+.2f}%)")
    
    # 获取持仓行情
    print("\n📈 持仓分析:")
    print("-"*70)
    
    total_market_value = 0
    total_profit = 0
    
    for code, pos in positions.items():
        quote = get_quote(code)
        if quote:
            current_price = quote['price']
            cost_price = pos['cost_price']
            shares = pos['shares']
            market_value = current_price * shares
            profit = (current_price - cost_price) * shares
            profit_pct = (current_price - cost_price) / cost_price * 100
            
            total_market_value += market_value
            total_profit += profit
            
            # 判断今日表现
            today_sentiment = "🟢" if quote['change_pct'] > 0 else "🔴" if quote['change_pct'] < 0 else "⚪"
            
            print(f"{today_sentiment} {pos['name']} ({code})")
            print(f"   现价：¥{current_price:.2f}  今日：{quote['change_pct']:+.2f}%")
            print(f"   区间：{quote['low']:.2f} - {quote['high']:.2f}")
            print(f"   成本：¥{cost_price:.2f}  持仓：{shares}股")
            print(f"   市值：¥{market_value:,.2f}")
            print(f"   盈亏：¥{profit:+,.2f} ({profit_pct:+.2f}%)")
            
            # 交易建议
            if profit_pct > 8:
                advice = "💰 止盈建议：考虑部分止盈"
            elif profit_pct < -5:
                advice = "🛑 止损建议：关注止损位"
            elif quote['change_pct'] > 3:
                advice = "📈 强势：持股待涨"
            elif quote['change_pct'] < -3:
                advice = "📉 弱势：注意风险"
            else:
                advice = "⚖️ 观望：持有"
            
            print(f"   建议：{advice}")
            print()
    
    # 账户总览
    cash = account['account']['cash']
    initial = account['account']['initial_capital']
    total_value = total_market_value + cash
    total_profit_pct = (total_value - initial) / initial * 100
    
    print("="*70)
    print("📊 账户总览:")
    print(f"   初始资金：¥{initial:,.2f}")
    print(f"   可用现金：¥{cash:,.2f}")
    print(f"   持仓市值：¥{total_market_value:,.2f}")
    print(f"   总资产：¥{total_value:,.2f}")
    print(f"   总盈亏：¥{total_profit:+,.2f} ({total_profit_pct:+.2f}%)")
    print("="*70)
    
    # 仓位分析
    position_ratio = total_market_value / total_value * 100
    print(f"\n📋 仓位分析:")
    print(f"   当前仓位：{position_ratio:.1f}%")
    if position_ratio > 80:
        print("   状态：🔴 高仓位")
    elif position_ratio > 50:
        print("   状态：🟡 中等仓位")
    else:
        print("   状态：🟢 低仓位")
    
    # 明日策略
    print("\n🎯 明日策略:")
    print("-"*70)
    
    # 读取 v9 优化结果
    try:
        with open('v9_optimization_results_enhanced.json', 'r', encoding='utf-8') as f:
            v9_result = json.load(f)
        model_accuracy = v9_result.get('current_accuracy', 0.5361)
        print(f"   模型准确率：{model_accuracy:.2%}")
    except:
        model_accuracy = 0.5361
        print(f"   模型准确率：{model_accuracy:.2%} (v9)")
    
    # 根据大盘给出策略
    if sh and sz:
        avg_change = (sh['change_pct'] + sz['change_pct']) / 2
        if avg_change > 1:
            print("   市场情绪：🟢 乐观")
            print("   策略建议：可适当加仓，关注强势股")
        elif avg_change < -1:
            print("   市场情绪：🔴 谨慎")
            print("   策略建议：控制仓位，注意止损")
        else:
            print("   市场情绪：🟡 震荡")
            print("   策略建议：持股观望，等待方向")
    
    print("\n" + "="*70)
    print("✅ 复盘报告生成完成")
    print("="*70)
    
    # 保存报告
    report = {
        'report_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'report_type': 'daily_review',
        'account': {
            'total_value': total_value,
            'cash': cash,
            'market_value': total_market_value,
            'total_profit': total_profit,
            'total_profit_pct': total_profit_pct,
            'position_ratio': position_ratio
        },
        'positions': {
            code: {
                'name': pos['name'],
                'current_price': get_quote(code)['price'] if get_quote(code) else 0,
                'change_pct': get_quote(code)['change_pct'] if get_quote(code) else 0,
                'profit': (get_quote(code)['price'] - pos['cost_price']) * pos['shares'] if get_quote(code) else 0,
                'profit_pct': (get_quote(code)['price'] - pos['cost_price']) / pos['cost_price'] * 100 if get_quote(code) else 0
            }
            for code, pos in positions.items()
        },
        'market': {
            'shanghai': {'price': sh['price'], 'change_pct': sh['change_pct']} if sh else None,
            'shenzhen': {'price': sz['price'], 'change_pct': sz['change_pct']} if sz else None,
            'chinext': {'price': cy['price'], 'change_pct': cy['change_pct']} if cy else None
        },
        'model_accuracy': model_accuracy
    }
    
    with open('daily_review_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n📁 报告已保存：daily_review_report.json")
    
    return report

if __name__ == '__main__':
    generate_review_report()
