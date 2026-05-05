#!/usr/bin/env python3
"""
开盘预测报告 (9:00) — 增强版
使用 predict_with_regime() 获取市场状态 + 信号
"""

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from datetime import datetime
from core.data_pipeline import DataPipeline
from src.sequence_tower import SequenceTower

now = datetime.now().strftime('%Y-%m-%d %H:%M')

# 加载股票池
with open('stock_pool.json') as f:
    pool = json.load(f).get('watchlist', [])

pipe = DataPipeline()
results = []

EMOJI = {'BUY': '🟢', 'SELL': '🔴', 'HOLD': '⚪'}
REGIME_MAP = {
    'trend_up': '📈趋势上升',
    'trend_down': '📉趋势下降',
    'sideways': '➡️震荡盘整',
    'volatile': '🌪️高波动',
}

for stock in pool[:15]:
    symbol = stock['symbol']
    name = stock['name']
    try:
        code = symbol[2:] + '.' + ('SH' if symbol.startswith('SH') else 'SZ')
        df = pipe.full_pipeline(code, days=400, add_context=True)
        if df is None or len(df) < 60:
            results.append({'name': name, 'error': '数据不足'})
            continue

        tower = SequenceTower(feature_size=35)
        loaded = tower.load(f'models/{symbol.replace("SH","").replace("SZ","")}_{symbol[:2]}_sequence.pth')
        if not loaded:
            results.append({'name': name, 'error': '无模型'})
            continue

        # 用 predict_with_regime 获取带状态的信号
        r = tower.predict_with_regime(df)
        cp = df['close'].values[-1]

        results.append({
            'name': name,
            'symbol': code,
            'price': cp,
            'signal': r['signal'],
            'predicted_return': r['predicted_return'],
            'confidence': r['confidence'],
            'regime': r['regime'],
            'regime_label': REGIME_MAP.get(r.get('regime', ''), r.get('regime', 'unknown')),
        })

        # 打印
        emoji = EMOJI.get(r['signal'], '⚪')
        print(f"  {emoji} {name:>6s} {code:>10s} | ¥{cp:>8.2f} | {r['signal']:>4s} | "
              f"预期{r['predicted_return']:+.2%} | 置信度{r['confidence']:.1%} | "
              f"{r["regime"]}")

    except Exception as e:
        results.append({'name': name, 'error': str(e)[:30]})
        print(f"  ❌ {name}: {str(e)[:30]}")

# 统计
buys = [r for r in results if r.get('signal') == 'BUY']
sells = [r for r in results if r.get('signal') == 'SELL']
signals = [r for r in results if r.get('signal') in ('BUY', 'SELL')]
hold_count = len([r for r in results if r.get("signal") == "HOLD"])
print(f"📊 汇总: {len(pool)}只 → 🟢买入{len(buys)}只 🔴卖出{len(sells)}只 ⚪{hold_count}只")
if signals:
    avg_conf = np.mean([r['confidence'] for r in signals])
    avg_ret = np.mean([r['predicted_return'] for r in signals])
    print(f"  平均置信度: {avg_conf:.1%} | 平均预期收益(5日): {avg_ret:+.2%}")

# 输出 JSON 供微信推送
with open(Path(__file__).parent / 'reports' / 'morning_report.json', 'w') as f:
    json.dump({
        'time': now,
        'results': [{
            'name': r['name'],
            'symbol': r.get('symbol', ''),
            'price': r.get('price', None),
            'signal': r.get('signal', 'ERROR'),
            'confidence': r.get('confidence', 0),
            'predicted_return': r.get('predicted_return', 0),
            'regime': r.get('regime', 'unknown'),
        } for r in results],
    }, f, indent=2, ensure_ascii=False)

print(f"\n⚠️ 仅供参考，不构成投资建议")
