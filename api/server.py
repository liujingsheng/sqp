"""
Phase 1: FastAPI 主服务器
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
import json
import requests

from api.database import get_db, init_db
from src.predictor import StockPredictor


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

# ====== 初始化 ======
app = FastAPI(title="股票量化预测 API", version="2.0.0", docs_url="/docs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件 - Web面板
web_dir = Path(__file__).parent.parent / 'web'
if web_dir.exists():
    app.mount("/web", StaticFiles(directory=str(web_dir), html=True), name="web")

# 全局预测器
predictor = StockPredictor()

# ====== 数据模型 ======
class PredictRequest(BaseModel):
    symbol: str = Field(..., description="股票代码，如 301308.SZ")
    save: bool = Field(True, description="是否保存到数据库")

class PredictResponse(BaseModel):
    symbol: str
    name: str = ""
    current_price: float
    signal: str
    confidence: float
    predictions_5d: list
    factor_value: float
    factor_momentum: float
    factor_quality: float
    factor_sentiment: float
    transformer_conf: float

class TradeRequest(BaseModel):
    stock_code: str
    side: str = Field(..., pattern="^(buy|sell)$")
    quantity: int = Field(..., gt=0)
    price: Optional[float] = None

# ====== 启动事件 ======
# Cache storage
_cache = {'rotation': None, 'north': None, 'rotation_ts': 0, 'north_ts': 0}

def _refresh_cache():
    import time
    now = time.time()
    from src.industry_rotation import IndustryRotationDetector
    from src.north_bound_flow import NorthBoundFlow
    
    if now - _cache['rotation_ts'] > 120:
        try:
            _cache['rotation'] = IndustryRotationDetector().detect_rotation()
            _cache['rotation_ts'] = now
        except:
            pass
    
    if now - _cache['north_ts'] > 120:
        try:
            _cache['north'] = NorthBoundFlow().get_north_flow()
            _cache['north_ts'] = now
        except:
            pass

@app.on_event("startup")
async def startup():
    init_db()
    print("🚀 API 服务启动成功")
    _refresh_cache()
    print("✅ 缓存初始化完成")

# ====== 首页 ======
from fastapi.responses import JSONResponse
import logging
# 日志由 launcher.py 统一管理，这里仅保留 logger 引用
_logger = logging.getLogger("webapp")

from pydantic import BaseModel

class LogEntry(BaseModel):
    msg: str
    type: str = ""

@app.post("/api/log")
async def write_log(entry: LogEntry):
    """接收前端日志并写入文件"""
    try:
        level_map = {"err": "ERROR", "warn": "WARNING", "ok": "INFO"}
        level = level_map.get(entry.type, "INFO")
        _logger.log(getattr(logging, level), entry.msg)
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.get("/api/log/history")
async def get_log_history(lines: int = 100):
    """读取最近日志"""
    try:
        log_path = Path(__file__).parent.parent / "logs" / "webapp.log"
        if not log_path.exists():
            return {"lines": []}
        with open(log_path, "r", encoding="utf-8") as f:
            all_lines = f.readlines()
        return {"lines": all_lines[-lines:]}
    except Exception as e:
        return {"lines": [], "error": str(e)}


@app.get("/", response_class=HTMLResponse)
async def root():
    web_index = Path(__file__).parent.parent / 'web' / 'index.html'
    if web_index.exists():
        html = web_index.read_text(encoding='utf-8')
        # Inject stock list into page (avoid API fetch for candidates)
        try:
            import sqlite3
            conn = sqlite3.connect(str(Path(__file__).parent.parent / 'data' / 'quant.db'))
            stocks = [{'code': r[0], 'name': r[1]} for r in conn.execute('SELECT code, name FROM stocks WHERE is_active = 1 ORDER BY code').fetchall()]
            conn.close()
            import json
            stock_json = json.dumps(stocks, ensure_ascii=False)
            inject = f'<script>const ALL_STOCKS = {stock_json};</script>'
            html = html.replace('<script>', inject + '<script>', 1)
        except:
            pass
        return HTMLResponse(html)
    return """
    <html>
    <head><title>股票量化预测 API</title>
    <style>
        body { font-family: -apple-system, sans-serif; max-width: 800px; margin: 40px auto; padding: 0 20px; }
        h1 { color: #2F5496; }
        .card { border: 1px solid #ddd; border-radius: 8px; padding: 20px; margin: 10px 0; }
        .endpoint { background: #f5f5f5; padding: 8px 12px; border-radius: 4px; font-family: monospace; }
    </style>
    </head>
    <body>
        <h1>📊 股票量化预测 API</h1>
        <div class="card">
            <h3>📖 API 文档</h3>
            <p><a href="/docs">Swagger UI</a> | <a href="/redoc">ReDoc</a></p>
        </div>
        <div class="card">
            <h3>🔗 常用接口</h3>
            <div class="endpoint">GET /api/stocks</div>
            <div class="endpoint">GET /api/predict/{symbol}</div>
            <div class="endpoint">POST /api/predict</div>
            <div class="endpoint">GET /api/portfolio</div>
            <div class="endpoint">GET /api/industry-rotation</div>
        </div>
        <div class="card">
            <h3>⚡ 系统状态</h3>
            <p>✅ 运行中 | 模型: 130个</p>
        </div>
    </body>
    </html>
    """

# ====== 股票接口 ======
@app.get("/api/stocks")
async def list_stocks(sector: str = None, active: bool = True, limit: int = 200):
    """获取股票列表"""
    conn = get_db()
    query = "SELECT * FROM stocks WHERE is_active = ?"
    params = [1 if active else 0]
    if sector:
        query += " AND sector = ?"
        params.append(sector)
    query += f" ORDER BY name LIMIT {limit}"
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return {"total": len(rows), "stocks": [dict(r) for r in rows]}

# ====== 预测接口 ======
@app.get("/api/predict/{symbol}")
async def predict_get(symbol: str, save: bool = True):
    """预测股票 - GET 方式"""
    return await _do_predict(symbol, save)

@app.post("/api/predict", response_model=PredictResponse)
async def predict_post(req: PredictRequest):
    """预测股票 - POST 方式"""
    result = await _do_predict(req.symbol, req.save)
    return PredictResponse(**result)


def _lookup_stock_name(symbol: str) -> str:
    """从 stock_pool.json 查找股票名称（支持多种 symbol 格式）"""
    try:
        pool_path = Path(__file__).parent.parent / 'stock_pool.json'
        with open(pool_path) as f:
            pool = json.load(f)
        watchlist = pool.get('watchlist', [])
        query = symbol.upper().strip()
        for ext in ['.SH', '.SZ', '.BJ', '.HK']:
            if query.endswith(ext) and query[:-3].isdigit():
                query = ext[1:] + query[:-3]
                break
        bare_code = query.replace('.SH','').replace('.SZ','').replace('.BJ','').replace('.HK','')
        for stock in watchlist:
            s = stock.get('symbol', '').upper()
            if s == query or s[2:] == bare_code:
                return stock.get('name', symbol)
    except Exception:
        pass
    return symbol

async def _do_predict(symbol: str, save: bool = True):
    try:
        # Validate symbol
        if not symbol or not any(c.isdigit() for c in symbol):
            return {"symbol": symbol, "name": _lookup_stock_name(symbol), "signal": "HOLD", "confidence": 0, "current_price": 0, "predictions_5d": [], "factor_value": 0, "factor_momentum": 0, "factor_quality": 0, "factor_sentiment": 0, "transformer_conf": 0, "error": "无效的股票代码"}
        result = predictor.predict(symbol, days=120)

        signal = result.signal if hasattr(result, 'signal') else result.get('signal', 'HOLD')
        confidence = result.confidence if hasattr(result, 'confidence') else result.get('confidence', 0)
        price = result.current_price if hasattr(result, 'current_price') else result.get('current_price', 0)

        prices = result.predicted_prices if hasattr(result, 'predicted_prices') else result.get('predicted_prices', [])
        returns = result.predicted_returns if hasattr(result, 'predicted_returns') else result.get('predicted_returns', [])

        fc = result.factor_contributions if hasattr(result, 'factor_contributions') else {}
        value = fc.get('value', {}).get('score', 0) if isinstance(fc, dict) else 0
        momentum = fc.get('momentum', {}).get('score', 0) if isinstance(fc, dict) else 0
        quality = fc.get('quality', {}).get('score', 0) if isinstance(fc, dict) else 0
        sentiment = fc.get('sentiment', {}).get('score', 0) if isinstance(fc, dict) else 0

        transformer_conf = 0
        if hasattr(result, 'transformer_attention'):
            ta = result.transformer_attention
            if isinstance(ta, dict):
                transformer_conf = float(ta.get('confidence', 0.5) or 0.5)

        pred_5d = [{"day": i+1, "price": round(p, 2), "return": round(r*100, 2)}
                   for i, (p, r) in enumerate(zip(prices[:5], returns[:5]))]

        stock_name = _lookup_stock_name(symbol)
        resp = {
            "symbol": symbol,
            "name": stock_name,
            "current_price": round(float(price), 2),
            "signal": signal,
            "confidence": round(float(confidence) * 100, 2),
            "predictions_5d": pred_5d,
            "factor_value": round(float(value), 2),
            "factor_momentum": round(float(momentum), 2),
            "factor_quality": round(float(quality), 2),
            "factor_sentiment": round(float(sentiment), 2),
            "transformer_conf": round(float(transformer_conf) * 100, 2),
        }

        # 保存到数据库
        if save:
            conn = get_db()
            # Normalize stock code: 600519.SH -> SH600519
            db_code = symbol
            for ext in ['.SH', '.SZ', '.HK']:
                if db_code.endswith(ext) and db_code[:-3].isdigit():
                    db_code = ext[1:] + db_code[:-3]
                    break
            
            # Also try to insert/ignore the stock if not exists
            conn.execute("INSERT OR IGNORE INTO stocks (code, name) VALUES (?, ?)", (db_code, symbol))
            
            conn.execute("""
                INSERT INTO predictions 
                (stock_code, signal, confidence, current_price, predicted_5d_price, predicted_return_5d,
                 transformer_conf, factor_value, factor_momentum, factor_quality, factor_sentiment)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                db_code, signal, confidence, price,
                pred_5d[-1]['price'] if pred_5d else 0,
                pred_5d[-1]['return'] if pred_5d else 0,
                transformer_conf, value, momentum, quality, sentiment,
            ))
            conn.commit()
            conn.close()

        # NumPy安全序列化
        return json.loads(json.dumps(resp, cls=NpEncoder))

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")

# ====== 持仓接口 ======
@app.get("/api/portfolio")
async def get_portfolio():
    """获取持仓"""
    conn = get_db()
    rows = conn.execute("""
        SELECT p.*, s.name, s.sector 
        FROM positions p 
        JOIN stocks s ON p.stock_code = s.code 
        WHERE p.quantity > 0
    """).fetchall()
    account = conn.execute("SELECT * FROM account WHERE id=1").fetchone()
    conn.close()

    positions = [dict(r) for r in rows]
    total_value = sum(p['current_value'] for p in positions) if positions else 0

    return {
        "positions": positions,
        "account": dict(account) if account else {},
        "total_position_value": round(total_value, 2),
        "total_assets": round(total_value + (account['current_balance'] if account else 0), 2),
    }

@app.post("/api/trade")
async def execute_trade(req: TradeRequest):
    """执行交易"""
    conn = get_db()

    # 获取价格
    stock = conn.execute("SELECT * FROM stocks WHERE code=?", (req.stock_code,)).fetchone()
    if not stock:
        conn.close()
        raise HTTPException(status_code=404, detail="股票不存在")

    price = req.price
    if not price:
        try:
            result = predictor.predict(req.stock_code, days=5)
            price = result.current_price if hasattr(result, 'current_price') else 0
        except:
            price = 0

    if price <= 0:
        conn.close()
        raise HTTPException(status_code=400, detail="无法获取价格")

    # A股规则：最小交易单位100股（1手）
    if req.quantity % 100 != 0:
        raise HTTPException(status_code=400, detail=f'A股最小交易单位为100股（1手），当前数量{req.quantity}不符合要求')
    
    total = price * req.quantity
    fee = round(total * 0.0003, 2)  # 万三手续费

    conn.execute("""
        INSERT INTO trades (stock_code, side, quantity, price, total, fee)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (req.stock_code, req.side, req.quantity, price, total, fee))

    # 更新持仓
    if req.side == 'buy':
        existing = conn.execute("SELECT * FROM positions WHERE stock_code=?", (req.stock_code,)).fetchone()
        if existing:
            new_qty = existing['quantity'] + req.quantity
            new_cost = (existing['avg_cost'] * existing['quantity'] + price * req.quantity) / new_qty
            conn.execute("""UPDATE positions SET quantity=?, avg_cost=?, updated_at=CURRENT_TIMESTAMP
                         WHERE stock_code=?""", (new_qty, new_cost, req.stock_code))
        else:
            conn.execute("""INSERT INTO positions (stock_code, quantity, avg_cost, current_value)
                         VALUES (?, ?, ?, ?)""", (req.stock_code, req.quantity, price, price * req.quantity))

        conn.execute("UPDATE account SET current_balance = current_balance - ?, updated_at=CURRENT_TIMESTAMP",
                     (total + fee,))
    else:
        conn.execute("""UPDATE positions SET quantity = quantity - ?, updated_at=CURRENT_TIMESTAMP
                     WHERE stock_code=?""", (req.quantity, req.stock_code))
        conn.execute("UPDATE account SET current_balance = current_balance + ?, updated_at=CURRENT_TIMESTAMP",
                     (total - fee,))

    conn.commit()
    account = conn.execute("SELECT * FROM account WHERE id=1").fetchone()
    conn.close()

    return {"status": "success", "total": round(total, 2), "fee": fee, "balance": round(account['current_balance'], 2)}

# ====== 行业轮动 ======
@app.get("/api/industry-rotation")
async def get_industry_rotation():
    """获取行业轮动排名（带缓存）"""
    _refresh_cache()
    if _cache['rotation']:
        return _cache['rotation']
    from src.industry_rotation import IndustryRotationDetector
    return IndustryRotationDetector().detect_rotation()

# ====== 北向资金 ======
@app.get("/api/north-bound")
async def get_north_bound():
    """获取北向资金数据（带缓存）"""
    _refresh_cache()
    if _cache['north']:
        return _cache['north']
    from src.north_bound_flow import NorthBoundFlow
    return NorthBoundFlow().get_north_flow()

# ====== 全球市场 ======
@app.get("/api/market-global")
async def get_global_market():
    """获取全球市场数据"""
    try:
        from src.cross_market import CrossMarketFactor
        cm = CrossMarketFactor()
        snap = cm.get_market_snapshot()
        return snap
    except Exception as e:
        return {"error": str(e)}

# ====== 预测历史 ======
@app.get("/api/predictions/history")
async def get_prediction_history(stock_code: str = None, limit: int = 50):
    """查看预测历史"""
    conn = get_db()
    query = "SELECT * FROM predictions"
    params = []
    if stock_code:
        query += " WHERE stock_code = ?"
        params.append(stock_code)
    query += " ORDER BY predicted_at DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return {"predictions": [dict(r) for r in rows]}

# ====== 系统状态 ======
@app.get("/api/status")
async def get_status():
    """系统状态"""
    conn = get_db()
    total_pred = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    total_trades = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    total_positions = conn.execute("SELECT COUNT(*) FROM positions WHERE quantity > 0").fetchone()[0]
    account = dict(conn.execute("SELECT * FROM account WHERE id=1").fetchone() or {})
    stock_count = conn.execute("SELECT COUNT(*) FROM stocks").fetchone()[0]
    conn.close()

    import os
    model_count = len([f for f in os.listdir(Path(__file__).parent.parent / 'models')
                       if f.endswith('.pth')])

    return {
        "status": "running",
        "stocks_in_pool": stock_count,
        "models_trained": model_count,
        "total_predictions": total_pred,
        "total_trades": total_trades,
        "open_positions": total_positions,
        "account_balance": account.get('current_balance', 0),
        "version": "2.0.0",
    }



# ====== 风控 ======
@app.get("/api/risk/check-trade")
async def check_trade(stock_code: str, quantity: int = 100, price: float = None):
    try:
        if not price:
            try:
                result = predictor.predict(stock_code, days=5)
                price = float(result.current_price) if hasattr(result, 'current_price') else 0
            except:
                price = 100
        from core.risk_manager import RiskManager
        rm = RiskManager()
        positions = []
        result = rm.check_trade(stock_code, price or 100, quantity, positions, 100000, {'confidence': 0.5})
        return result
    except Exception as e:
        return {'allowed': False, 'reason': str(e)}

@app.get("/api/risk/positions")
async def check_positions_risk():
    """检查所有持仓的风控状态"""
    from core.risk_manager import RiskManager
    rm = RiskManager()
    conn = get_db()
    rows = conn.execute("SELECT * FROM positions WHERE quantity > 0").fetchall()
    conn.close()
    alerts = []
    for row in rows:
        pos = dict(row)
        alert = rm.check_stop_loss(pos, pos.get('current_value',0)/max(pos.get('quantity',1),1))
        if alert['action'] == 'sell':
            alerts.append(alert)
    return {'total_positions': len(rows), 'stop_alerts': alerts}

# ====== 监控 ======
@app.get("/api/monitor/health")
async def get_health():
    from core.notifier import SystemMonitor
    m = SystemMonitor()
    return m.check_health()

@app.get("/api/monitor/run-all")
async def run_all_checks():
    from core.notifier import SystemMonitor
    m = SystemMonitor()
    return m.run_all_checks()

# ====== Phase 4: 多策略引擎 ======
@app.get("/api/strategies")
async def get_strategies():
    from core.strategy_engine import StrategyEngine
    return StrategyEngine.STRATEGIES

@app.get("/api/strategies/analyze/{symbol}")
async def analyze_strategy(symbol: str, strategy: str = "trend"):
    from core.strategy_engine import StrategyEngine
    import pandas as pd
    try:
        result = predictor.predict(symbol, days=120)
        price_df = result.get('price_df') if isinstance(result, dict) else None
        if price_df is None:
            # 从数据加载器获取
            df = predictor.data_loader.load_price_data(symbol, days=200)
            if df is None or len(df) < 20:
                return {'error': '数据不足'}
            price_df = df

        engine = StrategyEngine()
        return engine.analyze(price_df, strategy)
    except Exception as e:
        return {'error': str(e)}

@app.get("/api/strategies/ensemble/{symbol}")
async def ensemble_strategies(symbol: str):
    from core.strategy_engine import StrategyEngine
    try:
        df = predictor.data_loader.load_price_data(symbol, days=200)
        if df is None or len(df) < 20:
            return {'error': '数据不足'}
        engine = StrategyEngine()
        return engine.ensemble(df)
    except Exception as e:
        return {'error': str(e)}

@app.get("/api/backtest/ab")
async def ab_backtest(symbol: str = "600519.SH", strategy_a: str = "trend", strategy_b: str = "reversal"):
    from core.strategy_engine import BacktestAB
    try:
        df = predictor.data_loader.load_price_data(symbol, days=500)
        if df is None or len(df) < 100:
            return {'error': '数据不足'}
        ab = BacktestAB()
        return ab.run(df, strategy_a, strategy_b)
    except Exception as e:
        return {'error': str(e)}

# ====== Phase 4: 数据源灾备 ======
@app.get("/api/datasource/status")
async def datasource_status():
    from core.data_fallback import DataFallback
    df = DataFallback()
    return df.get_status()

# ====== Phase 4: 绩效分析 ======
@app.get("/api/performance")
async def get_performance():
    from core.data_fallback import PerformanceAnalytics
    conn = get_db()
    positions = [dict(r) for r in conn.execute("SELECT * FROM positions WHERE quantity > 0").fetchall()]
    trades = [dict(r) for r in conn.execute("SELECT * FROM trades ORDER BY traded_at DESC LIMIT 100").fetchall()]
    conn.close()
    pa = PerformanceAnalytics()
    return {
        'portfolio': pa.analyze_portfolio(positions, trades),
        'trades': pa.analyze_trades(trades),
    }


# ====== Phase 5: 自动信号引擎 ======
@app.get("/api/signals/scan")
async def scan_signals():
    from realtime.engine import AutoSignalEngine
    engine = AutoSignalEngine()
    signals = engine.scan_all()
    return {'signals': signals[:10], 'total': len(signals), 'timestamp': datetime.now().isoformat()}

@app.get("/api/signals/history")
async def get_signal_history(limit: int = 20):
    conn = get_db()
    try:
        rows = conn.execute('SELECT p.*, s.name FROM predictions p JOIN stocks s ON p.stock_code = s.code ORDER BY p.predicted_at DESC LIMIT ?', (limit,)).fetchall()
        signals = []
        for r in rows:
            d = dict(r)
            # Convert any bytes fields to float
            for k, v in d.items():
                if isinstance(v, bytes):
                    try:
                        d[k] = float(v)
                    except:
                        d[k] = 0
            signals.append(d)
    except:
        signals = []
    conn.close()
    return {'signals': signals}

@app.get("/api/logs")
async def get_logs(tail: int = 50):
    log_file = Path(__file__).parent.parent / 'logs' / 'notifications.log'
    if not log_file.exists():
        return {'logs': []}
    lines = log_file.read_text().strip().split(chr(10))
    return {'logs': lines[-tail:]}

@app.get("/api/stocks/search")
async def search_stocks(q: str = ''):
    conn = get_db()
    if q:
        rows = conn.execute('SELECT * FROM stocks WHERE name LIKE ? OR code LIKE ? LIMIT 20', (f'%{q}%', f'%{q}%')).fetchall()
    else:
        rows = conn.execute('SELECT * FROM stocks LIMIT 20').fetchall()
    conn.close()
    return {'stocks': [dict(r) for r in rows]}


# ====== Phase 6: GNN + 强化学习 ======
@app.get("/api/gnn/analyze")
async def gnn_analyze():
    from core.advanced.gnn import GNNAnalyzer
    from src.data_loader import DataLoader
    loader = DataLoader()
    symbols = ['600519.SH','000858.SZ','601318.SH','600036.SH',
               '300750.SZ','002594.SZ','600276.SH','000333.SZ']
    price_data = {}
    for s in symbols:
        df = loader.load_price_data(s, days=100)
        if df is not None:
            price_data[s] = df
    analyzer = GNNAnalyzer()
    result = analyzer.train(price_data)
    rotation = analyzer.predict_sector_rotation()
    return {'graph': result, 'rotation': rotation}

@app.get("/api/rl/optimize/{symbol}")
async def rl_optimize(symbol: str):
    from core.advanced.reinforcement import RLPositionOptimizer
    opt = RLPositionOptimizer()
    result = opt.optimize(symbol)
    return result


# ====== Phase 7: 数据增强 + 策略市场 ======
@app.get("/api/enhance/{symbol}")
async def enhance_prediction(symbol: str):
    from core.data_enhance.analyzer import DataEnhancer
    enhancer = DataEnhancer()
    # 先获取基础预测
    try:
        result = predictor.predict(symbol, days=120)
        base = {'signal': result.signal, 'confidence': float(result.confidence)}
    except:
        base = {}
    enhanced = enhancer.enhance_prediction(symbol, base)
    return enhanced

@app.get("/api/strategies/templates")
async def get_strategy_templates():
    from core.strategy_market.market import StrategyMarket
    market = StrategyMarket()
    return market.get_all_templates()

@app.get("/api/strategies/backtest-all/{symbol}")
async def backtest_all_strategies(symbol: str):
    from core.strategy_market.market import StrategyMarket
    from src.data_loader import DataLoader
    loader = DataLoader()
    df = loader.load_price_data(symbol, days=500)
    if df is None or len(df) < 100:
        return {'error': '数据不足'}
    market = StrategyMarket()
    result = market.run_comparison(df)
    market.save_leaderboard(symbol, result['strategies'])
    return result

@app.get("/api/strategies/leaderboard")
async def get_leaderboard(symbol: str = None):
    from core.strategy_market.market import StrategyMarket
    market = StrategyMarket()
    return market.get_leaderboard(symbol)


# ====== 候选股票列表 ======
@app.get("/api/candidates")
async def get_candidates(limit: int = 50, page: int = 1):
    '''候选列表 - 从数据库获取股票，实时价格'''
    import time
    conn = get_db()
    total = conn.execute('SELECT COUNT(*) FROM stocks WHERE is_active = 1').fetchone()[0]
    offset = (page - 1) * limit
    rows = conn.execute('SELECT code, name, sector FROM stocks WHERE is_active = 1 ORDER BY code LIMIT ? OFFSET ?', (limit, offset)).fetchall()
    conn.close()
    
    stocks = []
    for row in rows:
        code = row['code']
        name = row['name']
        price = 0
        try:
            import requests as req
            prefix = 'sh' if code.startswith('SH') else 'sz'
            clean = code[2:] if code.startswith(('SH','SZ')) else code
            url = f'https://hq.sinajs.cn/list={prefix}{clean}'
            resp = req.get(url, timeout=3, headers={'Referer':'https://finance.sina.com.cn'})
            if resp.text and '=' in resp.text:
                parts = resp.text.split('"')[1].split(',')
                if len(parts) > 3:
                    price = float(parts[3])
        except:
            pass
        
        stocks.append({
            'code': code,
            'name': name,
            'price': round(price, 2) if price > 0 else 0,
        })
    
    return {
        'stocks': stocks,
        'total': total,
        'page': page,
        'page_size': limit,
        'total_pages': (total + limit - 1) // limit,
    }
if __name__ == '__main__':
    import uvicorn
    print("🦐 启动量化预测 API...")
    uvicorn.run(app, host="0.0.0.0", port=18099)

async def get_candidates(limit: int = 50, page: int = 1):
    '''候选列表 - 纯缓存，秒级响应'''
    conn = get_db()
    total = conn.execute('SELECT COUNT(*) FROM stocks WHERE is_active = 1').fetchone()[0]
    offset = (page - 1) * limit
    rows = conn.execute('SELECT code, name FROM stocks WHERE is_active = 1 ORDER BY code LIMIT ? OFFSET ?', (limit, offset)).fetchall()
    conn.close()
    return {
        'stocks': [{'code': r['code'], 'name': r['name'], 'price': 0} for r in rows],
        'total': total,
        'page': page,
        'page_size': limit,
        'total_pages': (total + limit - 1) // limit,
    }

from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
import json
import requests

from api.database import get_db, init_db
from src.predictor import StockPredictor


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

# ====== 初始化 ======
app = FastAPI(title="股票量化预测 API", version="2.0.0", docs_url="/docs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件 - Web面板
web_dir = Path(__file__).parent.parent / 'web'
if web_dir.exists():
    app.mount("/web", StaticFiles(directory=str(web_dir), html=True), name="web")

# 全局预测器
predictor = StockPredictor()

# ====== 数据模型 ======
class PredictRequest(BaseModel):
    symbol: str = Field(..., description="股票代码，如 301308.SZ")
    save: bool = Field(True, description="是否保存到数据库")

class PredictResponse(BaseModel):
    symbol: str
    name: str = ""
    current_price: float
    signal: str
    confidence: float
    predictions_5d: list
    factor_value: float
    factor_momentum: float
    factor_quality: float
    factor_sentiment: float
    transformer_conf: float

class TradeRequest(BaseModel):
    stock_code: str
    side: str = Field(..., pattern="^(buy|sell)$")
    quantity: int = Field(..., gt=0)
    price: Optional[float] = None

# ====== 启动事件 ======
# Cache storage
_cache = {'rotation': None, 'north': None, 'rotation_ts': 0, 'north_ts': 0}

def _refresh_cache():
    import time
    now = time.time()
    from src.industry_rotation import IndustryRotationDetector
    from src.north_bound_flow import NorthBoundFlow
    
    if now - _cache['rotation_ts'] > 120:
        try:
            _cache['rotation'] = IndustryRotationDetector().detect_rotation()
            _cache['rotation_ts'] = now
        except:
            pass
    
    if now - _cache['north_ts'] > 120:
        try:
            _cache['north'] = NorthBoundFlow().get_north_flow()
            _cache['north_ts'] = now
        except:
            pass

@app.on_event("startup")
async def startup():
    init_db()
    print("🚀 API 服务启动成功")
    _refresh_cache()
    print("✅ 缓存初始化完成")

# ====== 首页 ======
@app.get("/", response_class=HTMLResponse)
async def root():
    web_index = Path(__file__).parent.parent / 'web' / 'index.html'
    if web_index.exists():
        html = web_index.read_text(encoding='utf-8')
        # Inject stock list into page (avoid API fetch for candidates)
        try:
            import sqlite3
            conn = sqlite3.connect(str(Path(__file__).parent.parent / 'data' / 'quant.db'))
            stocks = [{'code': r[0], 'name': r[1]} for r in conn.execute('SELECT code, name FROM stocks WHERE is_active = 1 ORDER BY code').fetchall()]
            conn.close()
            import json
            stock_json = json.dumps(stocks, ensure_ascii=False)
            inject = f'<script>const ALL_STOCKS = {stock_json};</script>'
            html = html.replace('<script>', inject + '<script>', 1)
        except:
            pass
        return HTMLResponse(html)
    return """
    <html>
    <head><title>股票量化预测 API</title>
    <style>
        body { font-family: -apple-system, sans-serif; max-width: 800px; margin: 40px auto; padding: 0 20px; }
        h1 { color: #2F5496; }
        .card { border: 1px solid #ddd; border-radius: 8px; padding: 20px; margin: 10px 0; }
        .endpoint { background: #f5f5f5; padding: 8px 12px; border-radius: 4px; font-family: monospace; }
    </style>
    </head>
    <body>
        <h1>📊 股票量化预测 API</h1>
        <div class="card">
            <h3>📖 API 文档</h3>
            <p><a href="/docs">Swagger UI</a> | <a href="/redoc">ReDoc</a></p>
        </div>
        <div class="card">
            <h3>🔗 常用接口</h3>
            <div class="endpoint">GET /api/stocks</div>
            <div class="endpoint">GET /api/predict/{symbol}</div>
            <div class="endpoint">POST /api/predict</div>
            <div class="endpoint">GET /api/portfolio</div>
            <div class="endpoint">GET /api/industry-rotation</div>
        </div>
        <div class="card">
            <h3>⚡ 系统状态</h3>
            <p>✅ 运行中 | 模型: 130个</p>
        </div>
    </body>
    </html>
    """

# ====== 股票接口 ======
@app.get("/api/stocks")
async def list_stocks(sector: str = None, active: bool = True, limit: int = 200):
    """获取股票列表"""
    conn = get_db()
    query = "SELECT * FROM stocks WHERE is_active = ?"
    params = [1 if active else 0]
    if sector:
        query += " AND sector = ?"
        params.append(sector)
    query += f" ORDER BY name LIMIT {limit}"
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return {"total": len(rows), "stocks": [dict(r) for r in rows]}

# ====== 预测接口 ======
@app.get("/api/predict/{symbol}")
async def predict_get(symbol: str, save: bool = True):
    """预测股票 - GET 方式"""
    return await _do_predict(symbol, save)

@app.post("/api/predict", response_model=PredictResponse)
async def predict_post(req: PredictRequest):
    """预测股票 - POST 方式"""
    result = await _do_predict(req.symbol, req.save)
    return PredictResponse(**result)

async def _do_predict(symbol: str, save: bool = True):
    try:
        # Validate symbol
        if not symbol or not any(c.isdigit() for c in symbol):
            return {"symbol": symbol, "name": _lookup_stock_name(symbol), "signal": "HOLD", "confidence": 0, "current_price": 0, "predictions_5d": [], "factor_value": 0, "factor_momentum": 0, "factor_quality": 0, "factor_sentiment": 0, "transformer_conf": 0, "error": "无效的股票代码"}
        result = predictor.predict(symbol, days=120)

        signal = result.signal if hasattr(result, 'signal') else result.get('signal', 'HOLD')
        confidence = result.confidence if hasattr(result, 'confidence') else result.get('confidence', 0)
        price = result.current_price if hasattr(result, 'current_price') else result.get('current_price', 0)

        prices = result.predicted_prices if hasattr(result, 'predicted_prices') else result.get('predicted_prices', [])
        returns = result.predicted_returns if hasattr(result, 'predicted_returns') else result.get('predicted_returns', [])

        fc = result.factor_contributions if hasattr(result, 'factor_contributions') else {}
        value = fc.get('value', {}).get('score', 0) if isinstance(fc, dict) else 0
        momentum = fc.get('momentum', {}).get('score', 0) if isinstance(fc, dict) else 0
        quality = fc.get('quality', {}).get('score', 0) if isinstance(fc, dict) else 0
        sentiment = fc.get('sentiment', {}).get('score', 0) if isinstance(fc, dict) else 0

        transformer_conf = 0
        if hasattr(result, 'transformer_attention'):
            ta = result.transformer_attention
            if isinstance(ta, dict):
                transformer_conf = float(ta.get('confidence', 0.5) or 0.5)

        pred_5d = [{"day": i+1, "price": round(p, 2), "return": round(r*100, 2)}
                   for i, (p, r) in enumerate(zip(prices[:5], returns[:5]))]

        stock_name = _lookup_stock_name(symbol)
        resp = {
            "symbol": symbol,
            "name": stock_name,
            "current_price": round(float(price), 2),
            "signal": signal,
            "confidence": round(float(confidence) * 100, 2),
            "predictions_5d": pred_5d,
            "factor_value": round(float(value), 2),
            "factor_momentum": round(float(momentum), 2),
            "factor_quality": round(float(quality), 2),
            "factor_sentiment": round(float(sentiment), 2),
            "transformer_conf": round(float(transformer_conf) * 100, 2),
        }

        # 保存到数据库
        if save:
            conn = get_db()
            # Normalize stock code: 600519.SH -> SH600519
            db_code = symbol
            for ext in ['.SH', '.SZ', '.HK']:
                if db_code.endswith(ext) and db_code[:-3].isdigit():
                    db_code = ext[1:] + db_code[:-3]
                    break
            
            # Also try to insert/ignore the stock if not exists
            conn.execute("INSERT OR IGNORE INTO stocks (code, name) VALUES (?, ?)", (db_code, symbol))
            
            conn.execute("""
                INSERT INTO predictions 
                (stock_code, signal, confidence, current_price, predicted_5d_price, predicted_return_5d,
                 transformer_conf, factor_value, factor_momentum, factor_quality, factor_sentiment)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                db_code, signal, confidence, price,
                pred_5d[-1]['price'] if pred_5d else 0,
                pred_5d[-1]['return'] if pred_5d else 0,
                transformer_conf, value, momentum, quality, sentiment,
            ))
            conn.commit()
            conn.close()

        # NumPy安全序列化
        return json.loads(json.dumps(resp, cls=NpEncoder))

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")

# ====== 持仓接口 ======
@app.get("/api/portfolio")
async def get_portfolio():
    """获取持仓"""
    conn = get_db()
    rows = conn.execute("""
        SELECT p.*, s.name, s.sector 
        FROM positions p 
        JOIN stocks s ON p.stock_code = s.code 
        WHERE p.quantity > 0
    """).fetchall()
    account = conn.execute("SELECT * FROM account WHERE id=1").fetchone()
    conn.close()

    positions = [dict(r) for r in rows]
    total_value = sum(p['current_value'] for p in positions) if positions else 0

    return {
        "positions": positions,
        "account": dict(account) if account else {},
        "total_position_value": round(total_value, 2),
        "total_assets": round(total_value + (account['current_balance'] if account else 0), 2),
    }

@app.post("/api/trade")
async def execute_trade(req: TradeRequest):
    """执行交易"""
    conn = get_db()

    # 获取价格
    stock = conn.execute("SELECT * FROM stocks WHERE code=?", (req.stock_code,)).fetchone()
    if not stock:
        conn.close()
        raise HTTPException(status_code=404, detail="股票不存在")

    price = req.price
    if not price:
        try:
            result = predictor.predict(req.stock_code, days=5)
            price = result.current_price if hasattr(result, 'current_price') else 0
        except:
            price = 0

    if price <= 0:
        conn.close()
        raise HTTPException(status_code=400, detail="无法获取价格")

    # A股规则：最小交易单位100股（1手）
    if req.quantity % 100 != 0:
        raise HTTPException(status_code=400, detail=f'A股最小交易单位为100股（1手），当前数量{req.quantity}不符合要求')
    
    total = price * req.quantity
    fee = round(total * 0.0003, 2)  # 万三手续费

    conn.execute("""
        INSERT INTO trades (stock_code, side, quantity, price, total, fee)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (req.stock_code, req.side, req.quantity, price, total, fee))

    # 更新持仓
    if req.side == 'buy':
        existing = conn.execute("SELECT * FROM positions WHERE stock_code=?", (req.stock_code,)).fetchone()
        if existing:
            new_qty = existing['quantity'] + req.quantity
            new_cost = (existing['avg_cost'] * existing['quantity'] + price * req.quantity) / new_qty
            conn.execute("""UPDATE positions SET quantity=?, avg_cost=?, updated_at=CURRENT_TIMESTAMP
                         WHERE stock_code=?""", (new_qty, new_cost, req.stock_code))
        else:
            conn.execute("""INSERT INTO positions (stock_code, quantity, avg_cost, current_value)
                         VALUES (?, ?, ?, ?)""", (req.stock_code, req.quantity, price, price * req.quantity))

        conn.execute("UPDATE account SET current_balance = current_balance - ?, updated_at=CURRENT_TIMESTAMP",
                     (total + fee,))
    else:
        conn.execute("""UPDATE positions SET quantity = quantity - ?, updated_at=CURRENT_TIMESTAMP
                     WHERE stock_code=?""", (req.quantity, req.stock_code))
        conn.execute("UPDATE account SET current_balance = current_balance + ?, updated_at=CURRENT_TIMESTAMP",
                     (total - fee,))

    conn.commit()
    account = conn.execute("SELECT * FROM account WHERE id=1").fetchone()
    conn.close()

    return {"status": "success", "total": round(total, 2), "fee": fee, "balance": round(account['current_balance'], 2)}

# ====== 行业轮动 ======
@app.get("/api/industry-rotation")
async def get_industry_rotation():
    """获取行业轮动排名（带缓存）"""
    _refresh_cache()
    if _cache['rotation']:
        return _cache['rotation']
    from src.industry_rotation import IndustryRotationDetector
    return IndustryRotationDetector().detect_rotation()

# ====== 北向资金 ======
@app.get("/api/north-bound")
async def get_north_bound():
    """获取北向资金数据（带缓存）"""
    _refresh_cache()
    if _cache['north']:
        return _cache['north']
    from src.north_bound_flow import NorthBoundFlow
    return NorthBoundFlow().get_north_flow()

# ====== 全球市场 ======
@app.get("/api/market-global")
async def get_global_market():
    """获取全球市场数据"""
    try:
        from src.cross_market import CrossMarketFactor
        cm = CrossMarketFactor()
        snap = cm.get_market_snapshot()
        return snap
    except Exception as e:
        return {"error": str(e)}

# ====== 预测历史 ======
@app.get("/api/predictions/history")
async def get_prediction_history(stock_code: str = None, limit: int = 50):
    """查看预测历史"""
    conn = get_db()
    query = "SELECT * FROM predictions"
    params = []
    if stock_code:
        query += " WHERE stock_code = ?"
        params.append(stock_code)
    query += " ORDER BY predicted_at DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return {"predictions": [dict(r) for r in rows]}

# ====== 系统状态 ======
@app.get("/api/status")
async def get_status():
    """系统状态"""
    conn = get_db()
    total_pred = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    total_trades = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    total_positions = conn.execute("SELECT COUNT(*) FROM positions WHERE quantity > 0").fetchone()[0]
    account = dict(conn.execute("SELECT * FROM account WHERE id=1").fetchone() or {})
    stock_count = conn.execute("SELECT COUNT(*) FROM stocks").fetchone()[0]
    conn.close()

    import os
    model_count = len([f for f in os.listdir(Path(__file__).parent.parent / 'models')
                       if f.endswith('.pth')])

    return {
        "status": "running",
        "stocks_in_pool": stock_count,
        "models_trained": model_count,
        "total_predictions": total_pred,
        "total_trades": total_trades,
        "open_positions": total_positions,
        "account_balance": account.get('current_balance', 0),
        "version": "2.0.0",
    }



# ====== 风控 ======
@app.get("/api/risk/check-trade")
async def check_trade(stock_code: str, quantity: int = 100, price: float = None):
    try:
        if not price:
            try:
                result = predictor.predict(stock_code, days=5)
                price = float(result.current_price) if hasattr(result, 'current_price') else 0
            except:
                price = 100
        from core.risk_manager import RiskManager
        rm = RiskManager()
        positions = []
        result = rm.check_trade(stock_code, price or 100, quantity, positions, 100000, {'confidence': 0.5})
        return result
    except Exception as e:
        return {'allowed': False, 'reason': str(e)}

@app.get("/api/risk/positions")
async def check_positions_risk():
    """检查所有持仓的风控状态"""
    from core.risk_manager import RiskManager
    rm = RiskManager()
    conn = get_db()
    rows = conn.execute("SELECT * FROM positions WHERE quantity > 0").fetchall()
    conn.close()
    alerts = []
    for row in rows:
        pos = dict(row)
        alert = rm.check_stop_loss(pos, pos.get('current_value',0)/max(pos.get('quantity',1),1))
        if alert['action'] == 'sell':
            alerts.append(alert)
    return {'total_positions': len(rows), 'stop_alerts': alerts}

# ====== 监控 ======
@app.get("/api/monitor/health")
async def get_health():
    from core.notifier import SystemMonitor
    m = SystemMonitor()
    return m.check_health()

@app.get("/api/monitor/run-all")
async def run_all_checks():
    from core.notifier import SystemMonitor
    m = SystemMonitor()
    return m.run_all_checks()

# ====== Phase 4: 多策略引擎 ======
@app.get("/api/strategies")
async def get_strategies():
    from core.strategy_engine import StrategyEngine
    return StrategyEngine.STRATEGIES

@app.get("/api/strategies/analyze/{symbol}")
async def analyze_strategy(symbol: str, strategy: str = "trend"):
    from core.strategy_engine import StrategyEngine
    import pandas as pd
    try:
        result = predictor.predict(symbol, days=120)
        price_df = result.get('price_df') if isinstance(result, dict) else None
        if price_df is None:
            # 从数据加载器获取
            df = predictor.data_loader.load_price_data(symbol, days=200)
            if df is None or len(df) < 20:
                return {'error': '数据不足'}
            price_df = df

        engine = StrategyEngine()
        return engine.analyze(price_df, strategy)
    except Exception as e:
        return {'error': str(e)}

@app.get("/api/strategies/ensemble/{symbol}")
async def ensemble_strategies(symbol: str):
    from core.strategy_engine import StrategyEngine
    try:
        df = predictor.data_loader.load_price_data(symbol, days=200)
        if df is None or len(df) < 20:
            return {'error': '数据不足'}
        engine = StrategyEngine()
        return engine.ensemble(df)
    except Exception as e:
        return {'error': str(e)}

@app.get("/api/backtest/ab")
async def ab_backtest(symbol: str = "600519.SH", strategy_a: str = "trend", strategy_b: str = "reversal"):
    from core.strategy_engine import BacktestAB
    try:
        df = predictor.data_loader.load_price_data(symbol, days=500)
        if df is None or len(df) < 100:
            return {'error': '数据不足'}
        ab = BacktestAB()
        return ab.run(df, strategy_a, strategy_b)
    except Exception as e:
        return {'error': str(e)}

# ====== Phase 4: 数据源灾备 ======
@app.get("/api/datasource/status")
async def datasource_status():
    from core.data_fallback import DataFallback
    df = DataFallback()
    return df.get_status()

# ====== Phase 4: 绩效分析 ======
@app.get("/api/performance")
async def get_performance():
    from core.data_fallback import PerformanceAnalytics
    conn = get_db()
    positions = [dict(r) for r in conn.execute("SELECT * FROM positions WHERE quantity > 0").fetchall()]
    trades = [dict(r) for r in conn.execute("SELECT * FROM trades ORDER BY traded_at DESC LIMIT 100").fetchall()]
    conn.close()
    pa = PerformanceAnalytics()
    return {
        'portfolio': pa.analyze_portfolio(positions, trades),
        'trades': pa.analyze_trades(trades),
    }


# ====== Phase 5: 自动信号引擎 ======
@app.get("/api/signals/scan")
async def scan_signals():
    from realtime.engine import AutoSignalEngine
    engine = AutoSignalEngine()
    signals = engine.scan_all()
    return {'signals': signals[:10], 'total': len(signals), 'timestamp': datetime.now().isoformat()}

@app.get("/api/signals/history")
async def get_signal_history(limit: int = 20):
    conn = get_db()
    try:
        rows = conn.execute('SELECT p.*, s.name FROM predictions p JOIN stocks s ON p.stock_code = s.code ORDER BY p.predicted_at DESC LIMIT ?', (limit,)).fetchall()
        signals = []
        for r in rows:
            d = dict(r)
            # Convert any bytes fields to float
            for k, v in d.items():
                if isinstance(v, bytes):
                    try:
                        d[k] = float(v)
                    except:
                        d[k] = 0
            signals.append(d)
    except:
        signals = []
    conn.close()
    return {'signals': signals}

@app.get("/api/logs")
async def get_logs(tail: int = 50):
    log_file = Path(__file__).parent.parent / 'logs' / 'notifications.log'
    if not log_file.exists():
        return {'logs': []}
    lines = log_file.read_text().strip().split(chr(10))
    return {'logs': lines[-tail:]}

@app.get("/api/stocks/search")
async def search_stocks(q: str = ''):
    conn = get_db()
    if q:
        rows = conn.execute('SELECT * FROM stocks WHERE name LIKE ? OR code LIKE ? LIMIT 20', (f'%{q}%', f'%{q}%')).fetchall()
    else:
        rows = conn.execute('SELECT * FROM stocks LIMIT 20').fetchall()
    conn.close()
    return {'stocks': [dict(r) for r in rows]}


# ====== Phase 6: GNN + 强化学习 ======
@app.get("/api/gnn/analyze")
async def gnn_analyze():
    from core.advanced.gnn import GNNAnalyzer
    from src.data_loader import DataLoader
    loader = DataLoader()
    symbols = ['600519.SH','000858.SZ','601318.SH','600036.SH',
               '300750.SZ','002594.SZ','600276.SH','000333.SZ']
    price_data = {}
    for s in symbols:
        df = loader.load_price_data(s, days=100)
        if df is not None:
            price_data[s] = df
    analyzer = GNNAnalyzer()
    result = analyzer.train(price_data)
    rotation = analyzer.predict_sector_rotation()
    return {'graph': result, 'rotation': rotation}

@app.get("/api/rl/optimize/{symbol}")
async def rl_optimize(symbol: str):
    from core.advanced.reinforcement import RLPositionOptimizer
    opt = RLPositionOptimizer()
    result = opt.optimize(symbol)
    return result


# ====== Phase 7: 数据增强 + 策略市场 ======
@app.get("/api/enhance/{symbol}")
async def enhance_prediction(symbol: str):
    from core.data_enhance.analyzer import DataEnhancer
    enhancer = DataEnhancer()
    # 先获取基础预测
    try:
        result = predictor.predict(symbol, days=120)
        base = {'signal': result.signal, 'confidence': float(result.confidence)}
    except:
        base = {}
    enhanced = enhancer.enhance_prediction(symbol, base)
    return enhanced

@app.get("/api/strategies/templates")
async def get_strategy_templates():
    from core.strategy_market.market import StrategyMarket
    market = StrategyMarket()
    return market.get_all_templates()

@app.get("/api/strategies/backtest-all/{symbol}")
async def backtest_all_strategies(symbol: str):
    from core.strategy_market.market import StrategyMarket
    from src.data_loader import DataLoader
    loader = DataLoader()
    df = loader.load_price_data(symbol, days=500)
    if df is None or len(df) < 100:
        return {'error': '数据不足'}
    market = StrategyMarket()
    result = market.run_comparison(df)
    market.save_leaderboard(symbol, result['strategies'])
    return result

@app.get("/api/strategies/leaderboard")
async def get_leaderboard(symbol: str = None):
    from core.strategy_market.market import StrategyMarket
    market = StrategyMarket()
    return market.get_leaderboard(symbol)


# ====== 候选股票列表 ======
@app.get("/api/candidates")
async def get_candidates(limit: int = 50, page: int = 1):
    '''候选列表 - 从数据库获取股票，实时价格'''
    import time
    conn = get_db()
    total = conn.execute('SELECT COUNT(*) FROM stocks WHERE is_active = 1').fetchone()[0]
    offset = (page - 1) * limit
    rows = conn.execute('SELECT code, name, sector FROM stocks WHERE is_active = 1 ORDER BY code LIMIT ? OFFSET ?', (limit, offset)).fetchall()
    conn.close()
    
    stocks = []
    for row in rows:
        code = row['code']
        name = row['name']
        price = 0
        try:
            import requests as req
            prefix = 'sh' if code.startswith('SH') else 'sz'
            clean = code[2:] if code.startswith(('SH','SZ')) else code
            url = f'https://hq.sinajs.cn/list={prefix}{clean}'
            resp = req.get(url, timeout=3, headers={'Referer':'https://finance.sina.com.cn'})
            if resp.text and '=' in resp.text:
                parts = resp.text.split('"')[1].split(',')
                if len(parts) > 3:
                    price = float(parts[3])
        except:
            pass
        
        stocks.append({
            'code': code,
            'name': name,
            'price': round(price, 2) if price > 0 else 0,
        })
    
    return {
        'stocks': stocks,
        'total': total,
        'page': page,
        'page_size': limit,
        'total_pages': (total + limit - 1) // limit,
    }
if __name__ == '__main__':
    import uvicorn
    print("🦐 启动量化预测 API...")
    uvicorn.run(app, host="0.0.0.0", port=18099)
