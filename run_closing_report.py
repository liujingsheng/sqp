#!/usr/bin/env python3
"""
收盘预测报告 (15:00) — 增强版
对比开盘预测 vs 实际表现
"""

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from datetime import datetime
from core.data_pipeline import DataPipeline
from src.sequence_tower import SequenceTower

now = datetime.now().strftime('%Y-%m-%d %H:%M')

with open('stock_pool.json') as f:
    pool = json.load(f).get('watchlist', [])

pipe = DataPipeline()

# 加载早盘报告（如果有）
try:
    with open(Path(__file__).parent / 'reports' / 'morning_report.json') as f:
        morning = json.load(f)
    morning_map = {r['symbol']: r for r in morning.get('results', [])}
except:
    morning_map = {}

results = []
for stock in pool[:15]:
    symbol = stock['symbol']
    name = stock['name']
    try:
        code = symbol[2:] + '.' + ('SH' if symbol.startswith('SH') else 'SZ')
        df = pipe.full_pipeline(code, days=400, add_context=True)
        if df is None or len(df) < 60:
            continue

        tower = SequenceTower(feature_size=35)
        loaded = tower.load(f'models/{symbol.replace("SH","").replace("SZ","")}_{symbol[:2]}_sequence.pth')
        if not loaded:
            continue

        r = tower.predict_with_regime(df)
        cp = df['close'].values[-1]

        # 检查开盘预测的准确性
        morning_r = morning_map.get(code, {})
        morning_pred = morning_r.get('predicted_return', None)
        morning_px = morning_r.get('price', None)
        actual_return = (cp - morning_px) / morning_px if morning_px and morning_px > 0 else None

        entry = {
            'name': name, 'symbol': code,
            'price': cp,
            'signal': r['signal'],
            'predicted_return': r['predicted_return'],
            'confidence': r['confidence'],
            'regime': r['regime'],
            'morning_signal': morning_r.get('signal'),
            'actual_return': actual_return,
        }
        results.append(entry)

        # 带早盘对比的输出
        emoji = '🟢' if r['signal'] == 'BUY' else '🔴' if r['signal'] == 'SELL' else '⚪'
        morning_emoji = ''
        if morning_pred is not None and actual_return is not None:
            ok = '✅' if (morning_pred > 0) == (actual_return > 0) else '❌'
            morning_emoji = f' {ok}开盘{r"+" if morning_pred and morning_pred > 0 else ""}{morning_pred:+.2%}→实{actual_return:+.2%}'

        print(f"  {emoji} {name:>6s} ¥{cp:>8.2f} | {r['signal']:>4s} | "
              f"预期{r['predicted_return']:+.2%} | {r['confidence']:.0%}{morning_emoji}")

    except Exception as e:
        print(f"  ❌ {name}: {str(e)[:30]}")

# 统计
buy_count = sum(1 for r in results if r.get('signal') == 'BUY')
sell_count = sum(1 for r in results if r.get('signal') == 'SELL')
accuracies = [r for r in results if r.get('actual_return') is not None]
if accuracies:
    correct = sum(1 for r in accuracies if (r.get('morning_signal') == 'BUY' and r['actual_return'] > 0)
                  or (r.get('morning_signal') == 'SELL' and r['actual_return'] < 0))
    print(f"\n📊 开盘预测准确率: {correct}/{len(accuracies)} = {correct/len(accuracies)*100:.0f}%")

signals = [r for r in results if r.get('signal') in ('BUY', 'SELL')]
if signals:
    avg_conf = np.mean([r['confidence'] for r in signals])
    avg_ret = np.mean([r['predicted_return'] for r in signals])
    print(f"  平均置信度: {avg_conf:.1%} | 收盘预期: {avg_ret:+.2%}")

# 保存
Path(__file__).parent / 'reports' / 'closing_report.json'
with open(Path(__file__).parent / 'reports' / 'closing_report.json', 'w') as f:
    json.dump({
        'time': now,
        'results': [{
            'name': r['name'], 'symbol': r.get('symbol'), 'price': r.get('price'),
            'signal': r.get('signal'), 'confidence': r.get('confidence', 0),
            'predicted_return': r.get('predicted_return', 0),
            'regime': r.get('regime'),
        } for r in results],
    }, f, indent=2, ensure_ascii=False)

print(f"\n⚠️ 仅供参考，不构成投资建议")
