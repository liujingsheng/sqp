#!/usr/bin/env python3
"""V5.4 简单测试 - 不使用过滤层"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.predictor import StockPredictor
from data_loader import DataLoader

TEST_STOCKS = ["SZ301308", "SZ002371", "SH603501", "SZ300750", "SZ002475",
               "SH600519", "SZ000858", "SH600036", "SZ002202", "SZ002865"]

predictor = StockPredictor()
loader = DataLoader()

# 临时禁用过滤层
from src import prediction_filter
original_filter = prediction_filter.PredictionFilter.filter
def dummy_filter(self, tower_votes, base_signal, base_confidence):
    return base_signal, base_confidence
prediction_filter.PredictionFilter.filter = dummy_filter

print("=" * 60)
print("V5.4 简单测试 (无过滤层)")
print("=" * 60)

correct = 0
total = 0
signals = {'BUY': 0, 'SELL': 0, 'HOLD': 0}

for symbol in TEST_STOCKS:
    try:
        df = loader.load_price_data(symbol, days=360)
        if len(df) < 200:
            continue
        
        train_df = df.iloc[:-30].copy()
        test_df = df.iloc[-30:].copy()
        
        result = predictor.predict(symbol, df=train_df)
        
        if hasattr(result, 'signal'):
            signal = result.signal
            confidence = result.confidence
        else:
            signal = result.get('signal', 'HOLD')
            confidence = result.get('confidence', 0.5)
        
        signals[signal] += 1
        
        start_price = test_df['close'].iloc[0]
        end_price = test_df['close'].iloc[-1]
        actual_return = (end_price - start_price) / start_price
        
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
        print(f"{symbol}: ❌ {e}")

print()
print("=" * 60)
print(f"信号分布：BUY={signals['BUY']} SELL={signals['SELL']} HOLD={signals['HOLD']}")
final_rate = correct / total * 100 if total > 0 else 0
print(f"最终胜率：{final_rate:.1f}% ({correct}/{total})")
