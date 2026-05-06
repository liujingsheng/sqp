#!/usr/bin/env python3
"""
V5.4 全部回测脚本
- 回测所有 128 只股票
- 回测周期：180 天
- 策略：均线趋势 (MA5/MA20)
"""

import sys
import os
from pathlib import Path
import json
import time
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from core.backtest import BacktestEngineV2
import pandas as pd

# 配置
STOCK_POOL_FILE = Path(__file__).parent / 'stock_pool.json'
RESULTS_FILE = Path(__file__).parent / 'output' / f'backtest_v5.4_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'

def load_stock_pool():
    """加载股票池"""
    if not STOCK_POOL_FILE.exists():
        print(f"❌ 股票池文件不存在：{STOCK_POOL_FILE}")
        return []
    
    with open(STOCK_POOL_FILE) as f:
        data = json.load(f)
    
    return data.get('watchlist', [])


def backtest_all():
    """批量回测所有股票"""
    print('=' * 80)
    print('📊 V5.4 全部回测')
    print('=' * 80)
    print()
    print(f'回测配置:')
    print(f'  周期：360 天')
    print(f'  策略：均线趋势 (MA5/MA20)')
    print(f'  初始资金：¥100,000')
    print(f'  股票数量：待加载...')
    print()
    
    # 加载股票池
    stocks = load_stock_pool()
    if not stocks:
        print("❌ 股票池为空")
        return
    
    print(f'  股票数量：{len(stocks)} 只')
    print()
    
    # 初始化回测引擎
    engine = BacktestEngineV2(initial_capital=100000)
    
    # 回测结果
    results = []
    
    # 统计
    total = len(stocks)
    profitable = 0
    loss = 0
    total_return = 0
    
    print('=' * 80)
    print('开始回测...')
    print('=' * 80)
    print()
    
    for i, stock in enumerate(stocks, 1):
        symbol = stock.get('symbol', '')
        name = stock.get('name', '')
        
        try:
            # 回测
            result = engine.run(symbol, 'trend', days=360, 
                               params={'short_ma': 5, 'long_ma': 20, 'threshold': 0.005})
            
            m = result.get('metrics', {})
            ret = m.get('total_return', 0)
            sharpe = m.get('sharpe_ratio', 0)
            dd = m.get('max_drawdown', 0)
            trades = m.get('total_trades', 0)
            
            if ret > 0:
                profitable += 1
            else:
                loss += 1
            
            total_return += ret
            
            results.append({
                'rank': i,
                'symbol': symbol,
                'name': name,
                'return': ret,
                'return_pct': f'{ret*100:.1f}%',
                'sharpe': sharpe,
                'max_drawdown': dd,
                'trades': trades,
            })
            
            # 每 10 只打印进度
            if i % 10 == 0 or i == total:
                print(f'[{i}/{total}] {name} ({symbol}): {ret*100:+.1f}% 夏普={sharpe:.2f} 交易={trades}次')
        
        except Exception as e:
            print(f'[{i}/{total}] {name} ({symbol}): ❌ 错误 {str(e)[:30]}')
            results.append({
                'rank': i,
                'symbol': symbol,
                'name': name,
                'error': str(e)[:50],
            })
        
        # 避免 API 限制
        if i % 5 == 0:
            time.sleep(0.5)
    
    # 按收益排序
    results_sorted = sorted([r for r in results if 'return' in r], 
                           key=lambda x: x['return'], reverse=True)
    
    # 汇总统计
    print()
    print('=' * 80)
    print('📊 回测汇总')
    print('=' * 80)
    print()
    
    if results_sorted:
        avg_return = total_return / len(results_sorted) * 100
        win_rate = profitable / len(results_sorted) * 100
        
        # TOP 10
        print('🏆 TOP 10 收益:')
        for i, r in enumerate(results_sorted[:10], 1):
            print(f'  {i:2d}. {r["name"]:<12} ({r["symbol"]}): {r["return_pct"]:>10} 夏普={r["sharpe"]:>6.2f}')
        
        print()
        
        # BOTTOM 10
        print('📉 TOP 10 亏损:')
        for i, r in enumerate(results_sorted[-10:], 1):
            sym = r['symbol']
            ret = r['return_pct']
            nm = r['name']
            print(f'  {i:2d}. {nm:<12} ({sym:>10}) {ret:>10}')
        
        print()
        print('-' * 80)
        print(f'总计：{len(results_sorted)} 只股票')
        print(f'盈利：{profitable} 只 ({win_rate:.1f}%)')
        print(f'亏损：{loss} 只 ({100-win_rate:.1f}%)')
        print(f'平均收益：{avg_return:+.1f}%')
        print(f'总收益：  {total_return*100:+.1f}%')
    
    print()
    print('=' * 80)
    print('✅ V5.4 全部回测完成')
    print('=' * 80)
    
    # 保存结果
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'total_stocks': len(stocks),
            'profitable': profitable,
            'loss': loss,
            'avg_return': avg_return if results_sorted else 0,
            'total_return': total_return,
            'results': results_sorted,
        }, f, ensure_ascii=False, indent=2)
    
    print()
    print(f'📁 结果已保存：{RESULTS_FILE}')


if __name__ == '__main__':
    backtest_all()
