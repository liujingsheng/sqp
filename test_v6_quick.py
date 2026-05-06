#!/usr/bin/env python3
"""V6.2 快速测试 - 只测 10 只股票"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.predictor import StockPredictor
from data_loader import DataLoader
import json

# 测试 10 只股票
TEST_STOCKS = [
    "SZ301308", "SZ002371", "SH603501", "SZ300750", "SZ002475",
    "SH600519", "SZ000858", "SH600036", "SZ002202", "SZ002865"
]

predictor = StockPredictor()
loader = DataLoader()

print("=" * 60)
print("V6.2 快速测试 (10 只股票)")
print("=" * 60)

correct = 0
total = 0

for symbol in TEST_STOCKS:
    try:
        # 加载数据
        df = loader.load_price_data(symbol, days=360)
        if len(df) < 200:
            print(f"{symbol}: 数据不足")
            continue
        
        # 训练集 + 测试集
        train_df = df.iloc[:-30].copy()
        test_df = df.iloc[-30:].copy()
        
        # 预测
        result = predictor.predict(symbol, df=train_df)
        
        if hasattr(result, 'signal'):
            signal = result.signal
            confidence = result.confidence
        else:
            signal = result.get('signal', 'HOLD')
            confidence = result.get('confidence', 0.5)
        
        # 实际走势
        start_price = test_df['close'].iloc[0]
        end_price = test_df['close'].iloc[-1]
        actual_return = (end_price - start_price) / start_price
        
        # 判断对错
        if signal == 'BUY' and actual_return > 0:
            correct += 1
            verdict = "✅"
        elif signal == 'SELL' and actual_return < 0:
            correct += 1
            verdict = "✅"
        elif signal == 'HOLD':
            verdict = "➖"
        else:
            verdict = "❌"
        
        total += 1
        win_rate = correct / total * 100 if total > 0 else 0
        
        print(f"{symbol}: {signal} ({confidence:.1%}) | 实际：{actual_return:+.1%} | {verdict} | 胜率：{win_rate:.1f}%")
        
    except Exception as e:
        print(f"{symbol}: ❌ 错误 - {e}")

print()
print("=" * 60)
final_rate = correct / total * 100 if total > 0 else 0
print(f"最终胜率：{final_rate:.1f}% ({correct}/{total})")
if final_rate >= 50:
    print("✅ 达标！")
else:
    print("❌ 未达标！")
