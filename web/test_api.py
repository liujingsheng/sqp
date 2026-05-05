#!/usr/bin/env python3
"""API Test Suite v2"""
import json, urllib.request, sys, time, urllib.parse

API = "http://127.0.0.1:18099"
PASS = 0
FAIL = 0

def check(name, url, method="GET", data=None):
    global PASS, FAIL
    try:
        if method == "GET":
            req = urllib.request.Request(url)
        else:
            req = urllib.request.Request(url,
                data=json.dumps(data).encode() if data else b"{}",
                headers={"Content-Type": "application/json"}, method=method)
        resp = json.loads(urllib.request.urlopen(req, timeout=30).read())
        PASS += 1
        print(f"  ✅ {name}")
        return resp
    except Exception as e:
        FAIL += 1
        print(f"  ❌ {name}: {e}")
        return None

print("=== P0.1 候选池 ===")
r = check("候选池列表", f"{API}/api/stocks?limit=6000&active=true")
r = check("搜索(名称)", f"{API}/api/stocks/search?active=false&q=" + urllib.parse.quote("北京文化"))
r = check("搜索(代码)", f"{API}/api/stocks/search?active=false&q=000802")
r = check("添加股票", f"{API}/api/stocks/add", "POST", {"code":"888888","name":"测试股票","sector":"测试"})
r = check("移除股票", f"{API}/api/stocks/remove", "POST", {"code":"888888"})

print("\n=== P0.2 预测 ===")
r = check("单只预测", f"{API}/api/predict", "POST", {"symbol":"000802"})
print(f"    signal={r.get('signal')} conf={r.get('confidence',0):.0f}% 预测={len(r.get('predictions_5d',[]))}d")

print("\n=== P0.3 训练 ===")
r = check("训练池列表", f"{API}/api/training/list")
r = check("训练进度", f"{API}/api/training/progress")

print("\n=== P0.4 持仓 ===")
r = check("持仓列表", f"{API}/api/portfolio")
print(f"    总资产={r.get('total_assets')} 持仓={len(r.get('positions',[]))}")
r = check("更新持仓", f"{API}/api/portfolio/update", "POST",
          {"symbol":"000802","name":"北京文化","quantity":100,"avg_cost":4.31,"current_price":4.35})
r = check("更新余额", f"{API}/api/portfolio/balance", "POST", {"balance":100000})
r = check("交易记录", f"{API}/api/portfolio/trades")
r = check("统计数据", f"{API}/api/stats")

print("\n=== P0.5 行情 ===")
r = check("实时行情", f"{API}/api/market/realtime?code=000802")
r = check("K线", f"{API}/api/kline/000802?days=30")
r = check("行业轮动", f"{API}/api/industry-rotation")

print("\n=== P1 回测 ===")
r = check("策略列表", f"{API}/api/strategies")
r = check("策略模板", f"{API}/api/strategies/templates")

print("\n=== P2 日志 ===")
r = check("写日志", f"{API}/api/log", "POST", {"message":"测试","level":"INFO"})
r = check("读日志", f"{API}/api/log/history?lines=5")

print(f"\n{'='*40}")
print(f"✅ {PASS}/{PASS+FAIL}   ❌ {FAIL}")
if FAIL: sys.exit(1)
