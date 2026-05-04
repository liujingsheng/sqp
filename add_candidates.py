"""Add candidate stock list API + Web page"""
import json

# === 1. Add API endpoint ===
with open('api/server.py') as f:
    content = f.read()

candidate_route = """

# ====== 候选股票列表 ======
@app.get("/api/candidates")
async def get_candidates(limit: int = 20):
    '''获取候选股票列表（按预测信号排序）'''
    import json as j
    from pathlib import Path
    
    pool_path = Path(__file__).parent.parent / 'stock_pool.json'
    if not pool_path.exists():
        return {'candidates': [], 'error': '股票池不存在'}
    
    pool = j.loads(pool_path.read_text()).get('watchlist', [])
    
    # Scan stocks and score them
    candidates = []
    for stock in pool[:30]:  # 限30只避免太慢
        symbol = stock['symbol']
        code = symbol[2:] + '.' + ('SH' if symbol.startswith('SH') else 'SZ')
        try:
            result = predictor.predict(code, days=60)
            conf = float(result.confidence) if hasattr(result, 'confidence') else 0
            sig = result.signal if hasattr(result, 'signal') else 'HOLD'
            price = float(result.current_price) if hasattr(result, 'current_price') else 0
            
            candidates.append({
                'code': code,
                'name': stock['name'],
                'sector': stock.get('sector', ''),
                'price': price,
                'signal': sig,
                'confidence': round(conf * 100, 1),
            })
        except:
            pass
    
    # Sort by confidence descending, BUY first
    candidates.sort(key=lambda x: (x['signal'] == 'BUY', x['confidence']), reverse=True)
    
    return {'candidates': candidates[:limit], 'total_scanned': len(candidates)}
"""

insert_pos = content.rfind('if __name__')
if insert_pos > 0:
    content = content[:insert_pos] + candidate_route + content[insert_pos:]
    with open('api/server.py', 'w') as f:
        f.write(content)
    print('API route added')
else:
    print('Could not insert route')
