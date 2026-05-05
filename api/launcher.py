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
        c = conn.execute("SELECT name FROM training_pool WHERE code=?", (code,))
        row = c.fetchone()
        conn.close()
        name = row[0] if row else code
        
        # 在后台线程启动真实训练
        import threading
        from core.trainer import train_single
        t = threading.Thread(target=train_single, args=(code, name))
        t.start()
        
        conn2 = get_conn()
        conn2.execute("UPDATE training_pool SET status='training' WHERE code=?", (code,))
        conn2.commit()
        conn2.close()
        return {"success": True, "message": f"开始训练 {name} ({code})"}
    except Exception as e:
        return {"success": False, "message": str(e)}

@app.get("/api/training/progress")
async def get_training_progress():
    """获取训练进度"""
    try:
        from core.trainer import get_status
        status = get_status()
        return status
    except Exception as e:
        return {"running": False, "error": str(e)}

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

@app.post("/api/training/batch-start")
async def batch_start_training(req: dict = None):
    """批量训练所有待训练股票"""
    try:
        from data.db import get_conn
        conn = get_conn()
        c = conn.execute("SELECT code, name FROM training_pool WHERE status='pending'")
        pending = [dict(r) for r in c.fetchall()]
        conn.close()
        
        if not pending:
            return {"success": False, "message": "没有待训练的股票"}
        
        # 标记为训练中
        conn = get_conn()
        for s in pending:
            conn.execute("UPDATE training_pool SET status='training' WHERE code=?", (s['code'],))
        conn.commit()
        conn.close()
        
        # 后台线程批量训练
        import threading
        from core.trainer import train_batch
        t = threading.Thread(target=train_batch, args=(pending,))
        t.start()
        
        return {
            "success": True,
            "message": f"开始训练 {len(pending)} 只股票",
            "total": len(pending),
            "stocks": [s['code'] for s in pending]
        }
    except Exception as e:
        return {"success": False, "message": str(e)}

# 实时行情路由（带 60 秒缓存）
_market_cache = {'data': None, 'ts': 0}

@app.get("/api/market/realtime")
async def get_realtime_market():
    """获取候选股票实时行情（缓存 60 秒）"""
    global _market_cache
    import time
    now = time.time()
    
    # 缓存有效则直接返回
    if _market_cache['data'] and now - _market_cache['ts'] < 60:
        return _market_cache['data']
    
    try:
        from core.market import get_realtime_prices
        import sqlite3
        from pathlib import Path
        db_path = Path(__file__).parent.parent / 'data' / 'quant.db'
        conn = sqlite3.connect(str(db_path))
        c = conn.execute("SELECT code FROM stocks WHERE is_active=1")
        codes = [f'{r[0]}.SZ' if r[0].startswith(('0','3','2')) else f'{r[0]}.SH' for r in c.fetchall()]
        conn.close()
        prices = get_realtime_prices(codes)
        result = {"success": True, "stocks": prices, "total": len(prices)}
        _market_cache = {'data': result, 'ts': now}
        return result
    except Exception as e:
        if _market_cache['data']:
            return _market_cache['data']  # 降级用缓存
        return {"success": False, "error": str(e)}

# K线数据路由
@app.get("/api/kline/{symbol}")
async def get_kline(symbol: str, days: int = 60):
    """获取真实K线数据"""
    try:
        from core.kline import ensure_kline
        klines = ensure_kline(symbol, days)
        return {"success": True, "symbol": symbol, "klines": klines, "total": len(klines)}
    except Exception as e:
        return {"success": False, "error": str(e)}

import logging as _logging

# ====== 日志系统 ======
_web_logger = _logging.getLogger('webapp')
_web_logger.setLevel(_logging.INFO)
_log_dir = Path(__file__).parent.parent / 'logs'
_log_dir.mkdir(exist_ok=True)
_log_handler = _logging.FileHandler(str(_log_dir / 'webapp.log'), encoding='utf-8')
_log_handler.setFormatter(_logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
_web_logger.addHandler(_log_handler)

# 后端关键点日志函数
def log_backend(msg: str, level: str = 'INFO'):
    """供后端模块调用的统一日志"""
    global _web_logger, _logging
    _web_logger.log(getattr(_logging, level, _logging.INFO), msg)
    print(f"[{level}] {msg}")

# 把 log_backend 注入到全局，供其他模块 import
import builtins as _b
_b._web_log = log_backend

# 请求日志中间件 — 自动记录每个 API 请求
from starlette.middleware.base import BaseHTTPMiddleware
import time

class RequestLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        path = request.url.path
        # 跳过静态文件和非业务接口
        if path.startswith(('/web/', '/docs', '/openapi')):
            return await call_next(request)
        start = time.time()
        try:
            response = await call_next(request)
            elapsed = int((time.time() - start) * 1000)
            method = request.method
            status = response.status_code
            # 只记录业务接口
            if path.startswith('/api/'):
                log_backend(f"{method} {path} → {status} ({elapsed}ms)", "INFO" if status < 400 else "WARNING")
            return response
        except Exception as e:
            elapsed = int((time.time() - start) * 1000)
            log_backend(f"{request.method} {path} → ERROR ({elapsed}ms): {e}", "ERROR")
            raise

app.add_middleware(RequestLogMiddleware)

@app.post('/api/log')
async def write_log(entry: dict):
    """前端日志写入文件"""
    try:
        msg = entry.get('msg', '')
        ltype = entry.get('type', '')
        level_map = {'err': _logging.ERROR, 'warn': _logging.WARNING, 'ok': _logging.INFO}
        level = level_map.get(ltype, _logging.INFO)
        _web_logger.log(level, msg)
        return {'success': True}
    except Exception as e:
        return {'success': False, 'error': str(e)}

@app.get('/api/log/history')
async def get_log_history(lines: int = 100):
    """读取日志文件"""
    try:
        log_file = _log_dir / 'webapp.log'
        if not log_file.exists():
            return {'lines': []}
        with open(log_file, 'r', encoding='utf-8') as f:
            all_lines = f.readlines()
        return {'lines': all_lines[-lines:]}
    except Exception as e:
        return {'lines': [], 'error': str(e)}

print("✅ 全部路由注册完成")
print(f"  路由总数: {len(app.router.routes)}")

if __name__ == "__main__":
    print("🚀 量化交易 v9 启动")
    print("   http://localhost:18099")
    print("   http://localhost:18099/web/v9.html")
    uvicorn.run(app, host="0.0.0.0", port=18099)
