"""
回测 API 路由 v2 — 连接新回测引擎
"""
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional, Dict, List

router = APIRouter(prefix="/api/backtest", tags=["回测"])

class BacktestRequest(BaseModel):
    symbol: str
    days: int = 180
    strategy: str = "trend"
    params: Optional[Dict] = None
    initial_capital: float = 1000000.0

class GridSearchRequest(BaseModel):
    symbol: str
    strategy: str = "trend"
    days: int = 180
    param_grid: Optional[Dict] = None

@router.post("/run")
async def run_backtest(req: BacktestRequest):
    """运行真实回测（v2 引擎）"""
    try:
        from core.backtest import BacktestEngineV2
        engine = BacktestEngineV2(initial_capital=req.initial_capital)
        result = engine.run(
            symbol=req.symbol,
            strategy=req.strategy,
            days=req.days,
            params=req.params or {}
        )
        return result
    except Exception as e:
        return {
            "success": False,
            "symbol": req.symbol,
            "strategy": req.strategy,
            "error": str(e)
        }

@router.get("/strategies")
async def list_strategies():
    """列出可用策略"""
    from core.backtest import BacktestEngineV2
    return {
        "strategies": list(BacktestEngineV2.STRATEGIES.keys())
    }

@router.post("/grid-search")
async def grid_search(req: GridSearchRequest):
    """网格搜索参数"""
    try:
        from core.backtest import run_grid_search
        results = run_grid_search(
            symbol=req.symbol,
            strategy=req.strategy,
            days=req.days,
            param_grid=req.param_grid
        )
        return {"success": True, "results": results}
    except Exception as e:
        return {"success": False, "error": str(e)}
