"""
启动脚本 v9 - 集成所有路由
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.db import init_db
init_db()

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="📊 量化交易 API v9", version="2.0.0", docs_url="/docs")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

web_dir = Path(__file__).parent.parent / 'web'
if web_dir.exists():
    app.mount("/web", StaticFiles(directory=str(web_dir), html=True), name="web")

# 注册所有路由
import importlib
# 避免执行 server.py 中的 uvicorn.run
import api.server as _server
app.router.routes.extend(_server.app.router.routes)

try:
    from api.routes_portfolio import router as pf_router
    app.include_router(pf_router)
    print("✅ 持仓路由已注册")
except Exception as e:
    print(f"⚠️ 持仓路由失败: {e}")

try:
    from api.routes_backtest import router as bt_router
    app.include_router(bt_router)
    print("✅ 回测路由已注册")
except Exception as e:
    print(f"⚠️ 回测路由失败: {e}")

print("✅ 所有路由已注册")

if __name__ == "__main__":
    print("🚀 量化交易 v9 启动...")
    print("   http://localhost:18099")
    uvicorn.run(app, host="0.0.0.0", port=18099)
