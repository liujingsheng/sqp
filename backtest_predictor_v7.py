#!/usr/bin/env python3
"""V7.2 Predictor 回测 - 使用 LSTM 模型预测"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.predictor import StockPredictor
from data_loader import DataLoader
import json
from datetime import datetime

STOCK_POOL = Path(__file__).parent / 'stock_pool.json'
RESULTS_FILE = Path(__file__).parent / 'output' / f'backtest_v7.2_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'

def load_pool():
    with open(STOCK_POOL) as f:
        return json.load(f).get('watchlist', [])

def backtest():
    print("=" * 70)
    print("📊 V7.2 LSTM Predictor 回测")
    print("=" * 70)
    
    stocks = load_pool()
    print(f"股票数量：{len(stocks)}只")
    
    predictor = StockPredictor()
    loader = DataLoader()
    
    results = []
    correct = 0
    total = 0
    buy_count = 0
    sell_count = 0
    hold_count = 0
    
    print("\n开始回测...")
    
    for i, stock in enumerate(stocks[:20], 1):  # 先测 20 只
        symbol = stock.get('symbol', '')
        name = stock.get('name', '')
        
        try:
            df = loader.load_price_data(symbol, days=400)
            if len(df) < 250:
                continue
            
            # 滚动预测
            trades = []
            for day in range(200, len(df) - 30, 30):
                train_df = df.iloc[:day].copy()
                test_df = df.iloc[day:day+30].copy()
                
                result = predictor.predict(symbol, df=train_df)
                signal = result.signal if hasattr(result, 'signal') else result.get('signal', 'HOLD')
                confidence = result.confidence if hasattr(result, 'confidence') else result.get('confidence', 0.5)
                
                start_price = test_df['close'].iloc[0]
                end_price = test_df['close'].iloc[-1]
                actual_return = (end_price - start_price) / start_price
                
                if signal == 'BUY':
                    buy_count += 1
                    if actual_return > 0:
                        correct += 1
                        verdict = "✅"
                    else:
                        verdict = "❌"
                elif signal == 'SELL':
                    sell_count += 1
                    if actual_return < 0:
                        correct += 1
                        verdict = "✅"
                    else:
                        verdict = "❌"
                else:
                    hold_count += 1
                    verdict = "➖"
                
                if signal != 'HOLD':
                    total += 1
                win_rate = correct / total * 100 if total > 0 else 0
                
                trades.append({'signal': signal, 'return': actual_return, 'correct': verdict})
            
            # 统计该股
            stock_correct = sum(1 for t in trades if t['correct'] == "✅")
            stock_total = len([t for t in trades if t['signal'] != 'HOLD'])
            stock_win = stock_correct / stock_total * 100 if stock_total > 0 else 0
            
            results.append({
                'symbol': symbol,
                'name': name,
                'win_rate': round(stock_win, 1),
                'trades': stock_total,
                'avg_return': round(sum(t['return'] for t in trades) / len(trades) * 100, 2) if trades else 0
            })
            
            print(f"[{i}/20] {name}: 胜率={stock_win:.1f}% ({stock_correct}/{stock_total}) 平均收益={results[-1]['avg_return']:+.1f}%")
            
        except Exception as e:
            print(f"[{i}/20] {name}: ❌ {e}")
    
    print("\n" + "=" * 70)
    print("📊 汇总")
    print("=" * 70)
    
    final_win = correct / total * 100 if total > 0 else 0
    print(f"\n总预测次数：{total}")
    print(f"BUY: {buy_count} | SELL: {sell_count} | HOLD: {hold_count}")
    print(f"正确：{correct} | 错误：{total - correct}")
    print(f"\n🎯 最终胜率：{final_win:.1f}%")
    
    if final_win >= 50:
        print("✅ 达标！超过行业平均 50%")
    elif final_win >= 45:
        print("⚠️ 接近达标 (45-50%)")
    else:
        print("❌ 未达标，需要继续优化")
    
    # 保存
    with open(RESULTS_FILE, 'w') as f:
        json.dump({'win_rate': final_win, 'results': results}, f, indent=2)
    print(f"\n结果已保存：{RESULTS_FILE}")
    
    return final_win

if __name__ == '__main__':
    win = backtest()
    sys.exit(0 if win >= 50 else 1)
