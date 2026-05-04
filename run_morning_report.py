#!/usr/bin/env python3
"""开盘预测报告 (9:00)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import json
from src.predictor import StockPredictor
from datetime import datetime

predictor = StockPredictor()
now = datetime.now().strftime('%Y-%m-%d %H:%M')

# 加载股票池
with open('stock_pool.json') as f:
    pool = json.load(f).get('watchlist', [])

print(f"📈 早安报告 {now}")
print("=" * 40)

results = []
for stock in pool[:10]:
    symbol = stock['symbol']
    name = stock['name']
    try:
        code = symbol[2:] + '.' + ('SH' if symbol.startswith('SH') else 'SZ')
        result = predictor.predict(code, days=120)
        results.append({'name': name, 'symbol': code,
                        'signal': result.signal,
                        'confidence': f"{result.confidence:.1%}",
                        'price': f"¥{result.current_price:.2f}"})
    except Exception as e:
        results.append({'name': name, 'symbol': symbol, 'error': str(e)[:30]})

for r in results:
    if 'error' in r:
        print(f"  ❌ {r['name']}: {r['error']}")
    else:
        emoji = '🟢' if r['signal'] == 'BUY' else '🔴' if r['signal'] == 'SELL' else '⚪'
        print(f"  {emoji} {r['name']:>6s} {r['symbol']:>10s} | {r['price']:>8s} | {r['signal']:>4s} | {r['confidence']}")

print("\n⚠️ 仅供参考，不构成投资建议")
