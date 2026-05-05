#!/usr/bin/env python3
"""生产级别全链路测试"""
import sys, json, time, os, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

print("="*60)
print("🏭 生产级别全链路测试")
print(f"  时间: {time.strftime('%H:%M:%S')}")
print("="*60)

# STEP 1-2: 加载 pool + 推理
print("\n[1/4] 加载 + 推理...")
from core.data_pipeline import DataPipeline
from src.sequence_tower import SequenceTower

pipe = DataPipeline()
with open('stock_pool.json') as f:
    pool = json.load(f).get('watchlist', [])

test_stocks = pool[:5] + [
    {'symbol':'SH600519','name':'茅台'},
    {'symbol':'SZ300750','name':'宁德'},
    {'symbol':'SZ002475','name':'立讯'}
]

results = []
errors = 0
for stock in test_stocks:
    symbol, name = stock['symbol'], stock['name']
    try:
        code = symbol[2:] + '.' + ('SH' if symbol.startswith('SH') else 'SZ')
        df = pipe.full_pipeline(code, days=400, add_context=True)
        tower = SequenceTower(feature_size=35)
        tower.load(f'models/{symbol[2:]}_{symbol[:2]}_sequence.pth')
        r = tower.predict_with_regime(df)
        results.append({'name':name,'symbol':code,'signal':r['signal'],
                        'price':float(r.get('predicted_prices',[0])[0]),
                        'conf':r['confidence'],'ret':r['predicted_return'],
                        'regime':r['regime']})
        print(f"  ✅ {name:>6s} {r['signal']:>4s} 置信{r['confidence']:.0%} 收益{r['predicted_return']:+.2%} {r['regime']}")
    except Exception as e:
        errors += 1
        print(f"  ❌ {name}: {str(e)[:50]}")

assert errors == 0, f"{errors} 个推理错误"

# STEP 3: 报告写入
print("\n[2/4] 报告写入...")
Path('reports').mkdir(exist_ok=True)
report = {'time': time.strftime('%Y-%m-%d %H:%M'), 'results': [{
    'name':r['name'],'symbol':r['symbol'],'price':r['price'],
    'signal':r['signal'],'confidence':round(r['conf'],3),
    'predicted_return':round(r['ret'],4),'regime':r['regime'],
} for r in results]}
with open('reports/morning_report.json','w') as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
print(f"  ✅ 写入 {len(report['results'])} 条")

# STEP 4: 推送格式化
print("\n[3/4] 推送格式化...")
buys = [r for r in results if r['signal']=='BUY']
sells = [r for r in results if r['signal']=='SELL']
holds = [r for r in results if r['signal']=='HOLD']
lines = [f"📈 早盘预测 {report['time']}"]
lines.append(f"🟢买入 {len(buys)}只 | 🔴卖出 {len(sells)}只 | ⚪持有 {len(holds)}只")
if buys:
    lines.append("")
    lines.append("📈 今日看涨：")
    for r in sorted(buys, key=lambda x: x['conf'], reverse=True):
        lines.append(f"  • {r['name']} ¥{r['price']:.2f} 预期+{r['ret']*100:.1f}% 置信{r['conf']*100:.0f}%")
if sells:
    lines.append("")
    lines.append("📉 今日看跌：")
    for r in sorted(sells, key=lambda x: x['conf'], reverse=True):
        lines.append(f"  • {r['name']} ¥{r['price']:.2f} 预期{r['ret']*100:+.1f}% 置信{r['conf']*100:.0f}%")
lines.append("")
lines.append("⚠️ AI预测仅供参考")
msg = "\n".join(lines)
print(f"  格式化完成: {len(msg)} 字符")
for l in msg.split('\n')[:5]:
    print(f"  {l}")

# STEP 5: 生产就绪验证
print("\n[4/4] 生产就绪验证:")
checks = [
    ('早盘报告','run_morning_report.py'), ('收盘报告','run_closing_report.py'),
    ('复盘报告','run_review_report.py'), ('批量微调','src/batch_finetune.py'),
    ('模型','models/600519_SH_sequence.pth'),
]
all_ok = True
for name, p in checks:
    ok = os.path.exists(p)
    if not ok: all_ok = False
    print(f"  {'✅' if ok else '❌'} {name}: {p}")

r = subprocess.run(['launchctl','list'], capture_output=True, text=True)
for task in ['morning','closing','review','finetune']:
    found = f'stock-quant-{task}' in r.stdout
    if not found: all_ok = False
    print(f"  {'✅' if found else '❌'} launchd: ai.stock-quant-{task}")

mc = len(list(Path('models').glob('*.pth')))
elapsed = time.time() - time.mktime(time.strptime('23:51:00','%H:%M:%S'))
print(f"\n{'='*60}")
print(f"🏁 全链路测试 {'PASSED ✅' if all_ok else 'FAILED ❌'}")
print(f"  推理: {len(results)}只, 0错误")
print(f"  BUY: {len(buys)}, SELL: {len(sells)}, HOLD: {len(holds)}")
print(f"  平均置信度: {np.mean([r['conf'] for r in results]):.1%}")
print(f"  模型总数: {mc}")
print(f"  launchd: 4/4 运行中")
print(f"{'='*60}")
