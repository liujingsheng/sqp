"""
实时行情模块 - 从东方财富获取实时股票价格
"""
import requests
import json
import re
import time

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
    'Referer': 'https://quote.eastmoney.com/'
}

def get_realtime_prices(symbols):
    """获取多只股票实时行情
    symbols: ['301308.SZ', '600519.SH', ...]
    returns: {code: {name, price, change_pct, volume, ...}}
    """
    if not symbols:
        return {}
    
    results = {}
    # 东方财富批量查询接口，一次最多 100 只
    codes = []
    for s in symbols:
        s = s.strip().upper()
        if s.endswith('.SZ'):
            codes.append(f"0.{s[:-3]}")
        elif s.endswith('.SH'):
            codes.append(f"1.{s[:-3]}")
        elif s.startswith(('0','3','2')):
            codes.append(f"0.{s}")
        else:
            codes.append(f"1.{s}")
    
    # 用东方财富行情接口
    secids = ','.join(codes)
    url = f"https://push2.eastmoney.com/api/qt/ulist.np/get"
    params = {
        'fltt': 2,
        'invt': 2,
        'fields': 'f2,f3,f4,f12,f14,f15,f16,f17,f18',
        'secids': secids
    }
    
    try:
        r = requests.get(url, params=params, headers=HEADERS, timeout=5)
        data = r.json()
        if data.get('data') and data['data'].get('diff'):
            for item in data['data']['diff']:
                code = item.get('f12', '')
                if code:
                    results[code] = {
                        'code': code,
                        'name': item.get('f14', ''),
                        'price': item.get('f2', 0),
                        'change_pct': item.get('f3', 0),
                        'change_price': item.get('f4', 0),
                        'high': item.get('f15', 0),
                        'low': item.get('f16', 0),
                        'open': item.get('f17', 0),
                        'volume': item.get('f18', 0)
                    }
    except Exception as e:
        print(f'[Realtime] 获取行情失败: {e}')
    
    return results

def get_realtime_price(symbol):
    """获取单只股票实时行情"""
    results = get_realtime_prices([symbol])
    code = symbol.replace('.SZ','').replace('.SH','').strip()
    return results.get(code, results.get(symbol, {}))

def get_active_stock_prices():
    """获取所有候选股票实时行情"""
    import sqlite3
    from pathlib import Path
    db_path = Path(__file__).parent.parent / 'data' / 'quant.db'
    conn = sqlite3.connect(str(db_path))
    c = conn.execute("SELECT code FROM stocks WHERE is_active=1")
    codes = [r[0] for r in c.fetchall()]
    conn.close()
    
    # 批量分批，每 50 只一批
    batch_size = 50
    all_prices = {}
    for i in range(0, len(codes), batch_size):
        batch = codes[i:i+batch_size]
        prices = get_realtime_prices(batch)
        all_prices.update(prices)
        time.sleep(0.3)
    
    return all_prices

if __name__ == '__main__':
    # 测试
    r = get_realtime_prices(['301308.SZ', '600519.SH'])
    print(json.dumps(r, ensure_ascii=False, indent=2))
