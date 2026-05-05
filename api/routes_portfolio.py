"""
持仓管理 API 路由
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.db import get_positions, update_position, remove_position, get_trades, save_trade, clear_positions, get_stats

router = APIRouter(prefix="/api", tags=["持仓"])

class TradeRequest(BaseModel):
    symbol: str
    side: str  # buy or sell
    quantity: int
    price: float

class PositionUpdate(BaseModel):
    symbol: str
    name: Optional[str] = None
    quantity: int
    avg_cost: float
    current_price: float

@router.get("/portfolio")
async def get_portfolio():
    """获取持仓列表"""
    positions = get_positions()
    stats = get_stats()
    return {
        "positions": positions,
        "total_positions": len(positions),
        "total_pnl": stats.get('total_pnl', 0)
    }

@router.post("/portfolio/trade")
async def execute_trade(request: TradeRequest):
    """执行交易"""
    try:
        # 保存交易记录
        save_trade(request.symbol, request.side, request.quantity, request.price)
        
        # 如果是买入，更新持仓
        if request.side == 'buy':
            # 这里需要更复杂的逻辑来更新持仓成本
            # 简化处理：直接更新
            pass
        
        return {"success": True, "message": "交易成功"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/portfolio/trades")
async def get_trade_history(limit: int = 100, symbol: Optional[str] = None):
    """获取交易历史"""
    trades = get_trades(limit=limit, symbol=symbol)
    return {"trades": trades, "total": len(trades)}

@router.delete("/portfolio/positions")
async def clear_all_positions():
    """清空所有持仓"""
    clear_positions()
    return {"success": True, "message": "已清空所有持仓"}

@router.get("/stats")
async def get_statistics():
    """获取统计数据"""
    stats = get_stats()
    return stats

@router.post("/portfolio/update")
async def update_portfolio_position(req: dict):
    """更新单只持仓"""
    try:
        symbol = req.get("symbol", "")
        name = req.get("name", symbol)
        quantity = int(req.get("quantity", 0))
        avg_cost = float(req.get("avg_cost", 0))
        current_price = float(req.get("current_price", 0))
        update_position(symbol, name, quantity, avg_cost, current_price)
        return {"success": True}
    except Exception as e:
        return {"success": False, "message": str(e)}

@router.post("/portfolio/balance")
async def update_portfolio_balance(req: dict):
    """更新账户余额"""
    try:
        balance = float(req.get("balance", 100000))
        from data.db import get_conn
        conn = get_conn()
        conn.execute("UPDATE account SET current_balance=?, updated_at=CURRENT_TIMESTAMP WHERE id=1", (balance,))
        conn.commit()
        conn.close()
        return {"success": True}
    except Exception as e:
        return {"success": False, "message": str(e)}
