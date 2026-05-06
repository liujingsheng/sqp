#!/usr/bin/env python3
"""
V6.0 回测脚本 - 使用 predictor.py 预测模型
- 回测所有 128 只股票
- 回测周期：180 天
- 策略：基于 predictor 的预测信号
"""

import sys
import os
from pathlib import Path
import json
import time
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from src.predictor import StockPredictor
import pandas as pd

# 配置
STOCK_POOL_FILE = Path(__file__).parent / 'stock_pool.json'
RESULTS_FILE = Path(__file__).parent / 'output' / f'backtest_v6.0_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'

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
    print('📊 V6.0 预测模型回测')
    print('=' * 80)
    print()
    print(f'回测配置:')
    print(f'  周期：180 天')
    print(f'  策略：Predictor 预测 (V6.2)')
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
    
    # 初始化预测器
    predictor = StockPredictor()
    
    # 回测结果
    results = []
    
    # 统计
    total = len(stocks)
    profitable = 0
    loss = 0
    total_return = 0
    correct_predictions = 0
    
    print('=' * 80)
    print('开始回测...')
    print('=' * 80)
    print()
    
    for i, stock in enumerate(stocks, 1):
        symbol = stock.get('symbol', '')
        name = stock.get('name', '')
        
        try:
            # 加载历史数据
            from data_loader import DataLoader
            loader = DataLoader()
            df = loader.load_price_data(symbol, days=360)
            
            if len(df) < 180:
                print(f"[{i}/{total}] {name} ({symbol}): 数据不足，跳过")
                continue
            
            # 滚动回测
            trades = []
            position = 0
            cash = 100000
            
            for day in range(180, len(df)):
                # 获取训练数据 (前 180 天)
                train_df = df.iloc[:day].copy()
                
                # 预测
                result = predictor.predict(symbol, df=train_df)
                # PredictionResult 对象或字典
                if hasattr(result, 'signal'):
                    signal = result.signal
                    confidence = result.confidence
                else:
                    signal = result.get('signal', 'HOLD')
                    confidence = result.get('confidence', 0.5)
                
                # 获取次日实际价格
                current_price = df['close'].iloc[day]
                next_price = df['close'].iloc[day + 1] if day + 1 < len(df) else current_price
                actual_return = (next_price - current_price) / current_price
                
                # 执行交易
                if signal == 'BUY' and position == 0:
                    # 买入
                    shares = int(cash * 0.95 / current_price)
                    if shares > 0:
                        cost = shares * current_price
                        cash -= cost
                        position = shares
                        trades.append({
                            'type': 'BUY',
                            'price': current_price,
                            'date': day,
                            'signal_conf': confidence
                        })
                
                elif signal == 'SELL' and position > 0:
                    # 卖出
                    revenue = position * current_price
                    cash += revenue
                    buy_price = trades[-1]['price'] if trades else current_price
                    trade_return = (current_price - buy_price) / buy_price
                    trades.append({
                        'type': 'SELL',
                        'price': current_price,
                        'date': day,
                        'return': trade_return
                    })
                    
                    # 统计预测准确率
                    if actual_return > 0:
                        correct_predictions += 1
                    position = 0
            
            # 清算剩余持仓
            if position > 0:
                final_price = df['close'].iloc[-1]
                cash += position * final_price
            
            # 计算总收益
            portfolio_value = cash
            total_ret = (portfolio_value - 100000) / 100000 * 100
            
            if total_ret > 0:
                profitable += 1
            else:
                loss += 1
            
            total_return += total_ret
            
            results.append({
                'rank': i,
                'symbol': symbol,
                'name': name,
                'return': round(total_ret, 2),
                'trades': len([t for t in trades if t['type'] == 'SELL']),
                'final_value': round(portfolio_value, 2)
            })
            
            status = '✅' if total_ret > 0 else '❌'
            print(f"[{i}/{total}] {name} ({symbol}): {status} {total_ret:+.1f}% 交易={len([t for t in trades if t['type'] == 'SELL'])}次")
            
        except Exception as e:
            print(f"[{i}/{total}] {name} ({symbol}): ❌ 错误 - {e}")
            results.append({
                'rank': i,
                'symbol': symbol,
                'name': name,
                'return': 0,
                'error': str(e)
            })
    
    print()
    print('=' * 80)
    print('📊 回测汇总')
    print('=' * 80)
    print()
    
    # 排序
    results.sort(key=lambda x: x['return'], reverse=True)
    
    # TOP 10 收益
    print('🏆 TOP 10 收益:')
    for r in results[:10]:
        if 'return' in r:
            print(f"   {r['rank']:2d}. {r['name']:<15} ({r['symbol']}): {r['return']:+8.1f}%")
    
    print()
    
    # TOP 10 亏损
    print('📉 TOP 10 亏损:')
    for r in sorted(results, key=lambda x: x.get('return', 0))[:10]:
        if 'return' in r:
            print(f"   {r['rank']:2d}. {r['name']:<15} ({r['symbol']}): {r['return']:8.1f}%")
    
    print()
    print('-' * 80)
    
    # 统计
    valid_results = [r for r in results if 'return' in r]
    win_rate = profitable / len(valid_results) * 100 if valid_results else 0
    avg_return = total_return / len(valid_results) if valid_results else 0
    
    print(f"""
总计：{len(valid_results)} 只股票
盈利：{profitable} 只 ({win_rate:.1f}%)
亏损：{loss} 只 ({100-win_rate:.1f}%)
平均收益：{avg_return:+.1f}%
总收益：  +{total_return:.1f}%
""")
    
    print('=' * 80)
    print('✅ V6.0 全部回测完成')
    print('=' * 80)
    
    # 保存结果
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    output = {
        'version': 'V6.0',
        'date': datetime.now().isoformat(),
        'config': {
            'period': '180 days',
            'strategy': 'Predictor V6.2',
            'initial_capital': 100000
        },
        'summary': {
            'total': len(valid_results),
            'profitable': profitable,
            'loss': loss,
            'win_rate': round(win_rate, 2),
            'avg_return': round(avg_return, 2),
            'total_return': round(total_return, 2)
        },
        'results': results
    }
    
    with open(RESULTS_FILE, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\n📁 结果已保存：{RESULTS_FILE}")
    
    return win_rate


if __name__ == '__main__':
    win_rate = backtest_all()
    print(f"\n🎯 最终胜率：{win_rate:.1f}%")
    
    if win_rate >= 50:
        print("✅ 达标！胜率超过 50% (行业平均以上)")
        sys.exit(0)
    else:
        print("❌ 未达标！胜率低于 50%，需要继续优化")
        sys.exit(1)
