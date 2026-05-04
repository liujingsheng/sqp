"""Phase 5: 添加路由到API服务器"""
with open('api/server.py') as f:
    content = f.read()

phase5_routes = """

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
    rows = conn.execute("""
        SELECT p.*, s.name FROM predictions p 
        JOIN stocks s ON p.stock_code = s.code 
        ORDER BY p.predicted_at DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return {'signals': [dict(r) for r in rows]}

# ====== Phase 5: 系统日志 ======
@app.get("/api/logs")
async def get_logs(tail: int = 50):
    log_file = Path(__file__).parent.parent / 'logs' / 'notifications.log'
    if not log_file.exists():
        return {'logs': []}
    lines = log_file.read_text().strip().split('\\n')
    return {'logs': lines[-tail:]}

# ====== Phase 5: 股票搜索 ======
@app.get("/api/stocks/search")
async def search_stocks(q: str = ''):
    conn = get_db()
    if q:
        rows = conn.execute("SELECT * FROM stocks WHERE name LIKE ? OR code LIKE ? LIMIT 20",
                          (f'%{q}%', f'%{q}%')).fetchall()
    else:
        rows = conn.execute("SELECT * FROM stocks LIMIT 20").fetchall()
    conn.close()
    return {'stocks': [dict(r) for r in rows]}
"""

# Insert before if __name__
insert_pos = content.rfind('if __name__')
if insert_pos > 0:
    content = content[:insert_pos] + phase5_routes + content[insert_pos:]
    with open('api/server.py', 'w') as f:
        f.write(content)
    print('✅ Phase 5 routes added')
