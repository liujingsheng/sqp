"""
启动脚本 - 直接集成用户路由
"""
import sys
from pathlib import Path

# 添加项目根目录
sys.path.insert(0, str(Path(__file__).parent.parent))

# 先导入路由模块
import importlib

# 初始化数据库
from data.db import init_db
init_db()

# 导入 FastAPI 和原始 app
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# 创建新应用
app = FastAPI(title="股票量化预测 API v8", version="2.0.0", docs_url="/docs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件
web_dir = Path(__file__).parent.parent / 'web'
if web_dir.exists():
    app.mount("/web", StaticFiles(directory=str(web_dir), html=True), name="web")

# 注册所有路由
# 1. 导入预测路由
import api.server
# 从原始 app 复制路由
app.router.routes.extend(api.server.app.router.routes)

# 2. 注册用户路由
from api.routes_user import router as user_router
app.include_router(user_router)
print("✅ 用户路由已注册")

# 3. 注册持仓路由
try:
    from api.routes_portfolio import router as portfolio_router
    app.include_router(portfolio_router)
    print("✅ 持仓路由已注册")
except:
    pass

print("🚀 量化预测系统 v8 启动...")
print(f"   Web: http://localhost:18099")
print(f"   API: http://localhost:18099/docs")
print(f"   v8: http://localhost:18099/web/v8.html")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=18099)
