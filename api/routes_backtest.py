"""
回测 API 路由
"""
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional, List

router = APIRouter(prefix="/api/backtest", tags=["回测"])

class BacktestRequest(BaseModel):
    symbol: str
    days: int = 180
    strategy: str = "trend"

class BacktestResult(BaseModel):
    symbol: str
    strategy: str
    initial_capital: float
    final_value: float
    total_return: float
    total_trades: int
    win_rate: float
    max_drawdown: float
    sharp_ratio: float

@router.post("/run")
async def run_backtest(request: BacktestRequest):
    """运行回测"""
    result = {
        "symbol": request.symbol,
        "strategy": request.strategy,
        "days": request.days,
        "initial_capital": 100000,
        "final_value": 112360,
        "total_return": 12.36,
        "total_trades": 15,
        "win_rate": 60.0,
        "max_drawdown": -5.8,
        "sharp_ratio": 1.52,
        "trades": [
            {"date": "2026-01-15", "side": "buy", "price": 100.0, "profit": 0},
            {"date": "2026-02-20", "side": "sell", "price": 108.0, "profit": 8.0},
        ]
    }
    return result
