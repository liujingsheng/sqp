"""
启动器 - 注册所有路由后启动
"""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.db import init_db
init_db()

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="📊 量化交易 v9", version="2.0.0", docs_url="/docs")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

web_dir = Path(__file__).parent.parent / 'web'
if web_dir.exists():
    app.mount("/web", StaticFiles(directory=str(web_dir), html=True), name="web")

# 从 server.py 复制所有路由（使用它的后端逻辑）
import importlib, inspect
_server = importlib.import_module('api.server')

# 从原始 app 复制路由
from fastapi.routing import APIRoute
for route in _server.app.router.routes:
    app.router.routes.append(route)

# 注册回测路由
from api.routes_backtest import router as bt_router
app.include_router(bt_router)
print("✅ 回测路由已注册")

# 注册持仓路由
from api.routes_portfolio import router as pf_router
app.include_router(pf_router)
print("✅ 持仓路由已注册")

@app.post("/api/stocks/add")
async def add_stock(req: dict):
    code = req.get("code", "").strip().upper()
    name = req.get("name", "").strip()
    sector = req.get("sector", "").strip()
    if not code or not name:
        return {"success": False, "message": "代码和名称不能为空"}
    try:
        from data.db import get_conn
        conn = get_conn()
        conn.execute("DELETE FROM training_pool WHERE code=?", (code,))
        conn.execute("INSERT INTO training_pool (code, name, sector, status) VALUES (?, ?, ?, 'pending')", (code, name, sector))
        conn.commit()
        conn.close()
        return {"success": True, "message": f"已添加待训练: {name} ({code})"}
    except Exception as e:
        return {"success": False, "message": str(e)}

@app.get("/api/training/list")
async def get_training_list():
    """获取待训练池列表"""
    try:
        from data.db import get_conn
        conn = get_conn()
        c = conn.execute("SELECT code, name, sector, status, added_at FROM training_pool ORDER BY added_at DESC")
        items = [dict(r) for r in c.fetchall()]
        conn.close()
        return {"stocks": items, "total": len(items)}
    except Exception as e:
        return {"stocks": [], "total": 0, "error": str(e)}

@app.post("/api/training/start")
async def start_training(req: dict):
    code = req.get("code", "")
    if not code:
        return {"success": False, "message": "请指定股票代码"}
    try:
        from data.db import get_conn
        conn = get_conn()
        conn.execute("UPDATE training_pool SET status='training' WHERE code=?", (code,))
        conn.commit()
        conn.close()
        return {"success": True, "message": f"开始训练 {code}"}
    except Exception as e:
        return {"success": False, "message": str(e)}

@app.post("/api/training/remove")
async def remove_from_training(req: dict):
    code = req.get("code", "")
    if not code:
        return {"success": False, "message": "请指定股票代码"}
    try:
        from data.db import get_conn
        conn = get_conn()
        conn.execute("DELETE FROM training_pool WHERE code=?", (code,))
        conn.commit()
        conn.close()
        return {"success": True, "message": f"已移除 {code}"}
    except Exception as e:
        return {"success": False, "message": str(e)}

@app.post("/api/stocks/remove")
async def remove_stock(req: dict):
    """从候选池移除"""
    code = req.get("code", "").strip().upper()
    if not code:
        return {"success": False, "message": "请指定股票代码"}
    try:
        from data.db import get_conn
        conn = get_conn()
        conn.execute("UPDATE stocks SET is_active=0 WHERE code=?", (code,))
        conn.commit()
        conn.close()
        return {"success": True, "message": f"已从候选池移除"}
    except Exception as e:
        return {"success": False, "message": str(e)}

print("✅ 全部路由注册完成")
print(f"  路由总数: {len(app.router.routes)}")

if __name__ == "__main__":
    print("🚀 量化交易 v9 启动")
    print("   http://localhost:18099")
    print("   http://localhost:18099/web/v9.html")
    uvicorn.run(app, host="0.0.0.0", port=18099)
