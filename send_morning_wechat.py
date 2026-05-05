#!/usr/bin/env python3
"""
发送早盘报告到微信
在 run_morning_report.py 执行后调用
"""

import sys, json
from pathlib import Path

REPORTS_DIR = Path(__file__).parent / 'reports'

try:
    with open(REPORTS_DIR / 'morning_report.json') as f:
        data = json.load(f)
except:
    print("⚠️ 无报告数据")
    sys.exit(1)

results = data.get('results', [])
buys = [r for r in results if r.get('signal') == 'BUY']
sells = [r for r in results if r.get('signal') == 'SELL']
holds = [r for r in results if r.get('signal') == 'HOLD']
errors = [r for r in results if r.get('signal') == 'ERROR']

lines = [f"📈 早盘预测 {data['time']}"]
lines.append(f"{'='*25}")
lines.append(f"🟢买入 {len(buys)}只 | 🔴卖出 {len(sells)}只 | ⚪持有 {len(holds)}只")

if buys:
    lines.append(f"\n📈 今日看涨：")
    for r in buys[:10]:
        lines.append(f"  {r['name']} ¥{r.get('price',0):.2f} | "
                     f"预期+{r.get('predicted_return',0)*100:.1f}% | "
                     f"置信度{r.get('confidence',0)*100:.0f}%")

if sells:
    lines.append(f"\n📉 今日看跌：")
    for r in sells[:10]:
        lines.append(f"  {r['name']} ¥{r.get('price',0):.2f} | "
                     f"预期{r.get('predicted_return',0)*100:+.1f}% | "
                     f"置信度{r.get('confidence',0)*100:.0f}%")

if errors:
    lines.append(f"\n❌ {len(errors)}只失败")

lines.append(f"\n⚠️ AI预测仅供参考")

print("\n".join(lines))
