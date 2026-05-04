#!/usr/bin/env python3
"""
数据源验证工具
- 检查腾讯财经 API 连接稳定性
- 测试备用数据源
"""
import requests
import time
from datetime import datetime

print("="*70)
print("🔍 数据源验证工具")
print("="*70)

# 测试股票代码
test_stocks = [
    ("sh600519", "贵州茅台"),
    ("sz300750", "宁德时代"),
    ("hk00700", "腾讯控股"),
]

# 腾讯财经 API 端点
tencent_endpoints = [
    "https://qt.gtimg.cn/q={code}",
    "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={code},day,,,100,qfq",
]

print("\n📡 测试腾讯财经 API...")
print("-"*70)

tencent_results = []
for code, name in test_stocks:
    results = []
    for endpoint in tencent_endpoints:
        url = endpoint.format(code=code)
        try:
            start = time.time()
            resp = requests.get(url, timeout=5)
            latency = (time.time() - start) * 1000
            status = "✅" if resp.status_code == 200 else "❌"
            results.append({
                "endpoint": endpoint[:50],
                "status": resp.status_code,
                "latency_ms": round(latency, 1),
                "success": resp.status_code == 200
            })
        except Exception as e:
            results.append({
                "endpoint": endpoint[:50],
                "status": "ERROR",
                "latency_ms": None,
                "success": False,
                "error": str(e)
            })
    tencent_results.append({"code": code, "name": name, "results": results})
    print(f"\n   {code} {name}:")
    for r in results:
        if r['success']:
            print(f"      {r['endpoint'][:40]}... {r['status']} ({r['latency_ms']:.0f}ms)")
        else:
            print(f"      {r['endpoint'][:40]}... ❌ 失败")

# 备用数据源测试
print("\n" + "="*70)
print("🔄 备用数据源测试...")
print("-"*70)

backup_sources = [
    {"name": "新浪财经", "url": "https://hq.sinajs.cn/list={code}"},
    {"name": "东方财富", "url": "https://push2.eastmoney.com/api/qt/stock/get?secid={code}"},
    {"name": "网易财经", "url": "https://api.money.126.net/data/feed/{code}"},
]

for source in backup_sources:
    print(f"\n   测试 {source['name']}...")
    code = "600519" if "eastmoney" in source['url'] else "600519"
    url = source['url'].format(code=code)
    try:
        start = time.time()
        resp = requests.get(url, timeout=5)
        latency = (time.time() - start) * 1000
        if resp.status_code == 200:
            print(f"      ✅ 可用 ({latency:.0f}ms)")
            source['status'] = 'available'
            source['latency_ms'] = round(latency, 1)
        else:
            print(f"      ❌ 不可用 (HTTP {resp.status_code})")
            source['status'] = 'unavailable'
    except Exception as e:
        print(f"      ❌ 错误：{e}")
        source['status'] = 'error'

# 生成验证报告
print("\n" + "="*70)
print("📊 数据源验证报告")
print("="*70)

tencent_success = sum(1 for s in tencent_results for r in s['results'] if r.get('success', False))
tencent_total = sum(1 for s in tencent_results for r in s['results'])
tencent_rate = tencent_success / tencent_total * 100 if tencent_total > 0 else 0

print(f"\n   腾讯财经 API: {tencent_success}/{tencent_total} 成功 ({tencent_rate:.0f}%)")

backup_available = sum(1 for s in backup_sources if s.get('status') == 'available')
print(f"   备用数据源：{backup_available}/{len(backup_sources)} 可用")

# 推荐配置
print("\n📋 推荐配置:")
print("-"*70)
if tencent_rate >= 80:
    print("   ✅ 腾讯财经 API 稳定，作为主数据源")
else:
    print("   ⚠️  腾讯财经 API 不稳定，建议启用备用源")

if backup_available > 0:
    print(f"   ✅ 已配置 {backup_available} 个备用数据源")
    for s in backup_sources:
        if s.get('status') == 'available':
            print(f"      - {s['name']} ({s.get('latency_ms', 'N/A')}ms)")

# 保存配置
config = {
    "update_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    "primary_source": {
        "name": "腾讯财经",
        "endpoints": tencent_endpoints,
        "success_rate": round(tencent_rate, 1),
        "status": "stable" if tencent_rate >= 80 else "unstable"
    },
    "backup_sources": [
        {"name": s['name'], "url": s['url'], "status": s.get('status')}
        for s in backup_sources
    ],
    "recommendation": "使用腾讯财经为主，新浪财经为备用" if backup_available > 0 else "仅使用腾讯财经"
}

import json
with open('data_sources_config.json', 'w', encoding='utf-8') as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

print("\n" + "="*70)
print("✅ 数据源验证完成")
print("📁 已保存：data_sources_config.json")
print("="*70)
