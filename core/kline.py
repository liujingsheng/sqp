"""
K线数据模块 - 获取/缓存/查询历史K线数据
"""
import requests
import json
import time
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
    'Referer': 'https://quote.eastmoney.com/'
}

DB_PATH = Path(__file__).parent.parent / 'data' / 'quant.db'

def init_kline_table():
    """初始化K线数据表"""
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS kline (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL,
            close REAL,
            high REAL,
            low REAL,
            volume REAL,
            UNIQUE(code, date)
        )
    ''')
    c.execute('CREATE INDEX IF NOT EXISTS idx_kline_code ON kline(code)')
    c.execute('CREATE INDEX IF NOT EXISTS idx_kline_date ON kline(date)')
    conn.commit()
    conn.close()
    print('✅ K线数据表已就绪')

def fetch_kline_from_eastmoney(symbol, days=90):
    """从东方财富获取日K线数据"""
    code = symbol.upper().strip()
    if code.endswith('.SZ'):
        secid = f"0.{code[:-3]}"
    elif code.endswith('.SH'):
        secid = f"1.{code[:-3]}"
    else:
        exchange = '0' if code.startswith(('0','3','2')) else '1'
        secid = f"{exchange}.{code}"
    
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        'secid': secid,
        'ut': 'fa5fd1943c7b386f172d6893dbfd32bb',
        'fields1': 'f1,f2,f3,f4,f5,f6',
        'fields2': 'f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61',
        'klt': '101',  # 日K线
        'fqt': '1',    # 前复权
        'end': '20500101',
        'lmt': days,
        '_': int(time.time() * 1000)
    }
    
    try:
        r = requests.get(url, params=params, headers=HEADERS, timeout=10)
        data = r.json()
        if data.get('data') and data['data'].get('klines'):
            items = []
            for line in data['data']['klines']:
                parts = line.split(',')
                items.append({
                    'date': parts[0],
                    'open': float(parts[1]),
                    'close': float(parts[2]),
                    'high': float(parts[3]),
                    'low': float(parts[4]),
                    'volume': float(parts[5]),
                    'amount': float(parts[6])
                })
            return items
    except Exception as e:
        print(f'[Kline] {symbol} 获取失败: {e}')
    
    return []

def save_kline_to_db(code, klines):
    """保存K线数据到数据库"""
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    saved = 0
    for k in klines:
        try:
            c.execute('''
                INSERT OR IGNORE INTO kline (code, date, open, close, high, low, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (code, k['date'], k['open'], k['close'], k['high'], k['low'], k['volume']))
            if c.rowcount > 0:
                saved += 1
        except:
            pass
    conn.commit()
    conn.close()
    return saved

def get_kline_from_db(code, days=60):
    """从数据库获取K线数据"""
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute('''
        SELECT date, open, close, high, low, volume 
        FROM kline WHERE code = ? 
        ORDER BY date DESC LIMIT ?
    ''', (code, days))
    rows = c.fetchall()
    conn.close()
    
    klines = []
    for r in reversed(rows):
        klines.append({
            'date': r[0],
            'open': r[1],
            'close': r[2],
            'high': r[3],
            'low': r[4],
            'volume': r[5]
        })
    return klines

def ensure_kline(symbol, days=90):
    """确保有K线数据（从API获取或从数据库读）"""
    code = symbol.replace('.SZ','').replace('.SH','')
    
    # 先从数据库查
    klines = get_kline_from_db(code, days)
    if len(klines) >= days * 0.8:
        return klines
    
    # 从API获取
    print(f'[Kline] 获取 {symbol} 近期K线...')
    klines = fetch_kline_from_eastmoney(symbol, days)
    if klines:
        saved = save_kline_to_db(code, klines)
        print(f'[Kline] 已保存 {saved} 条')
    
    return klines

def refresh_all_candidates():
    """刷新所有候选股票的K线数据"""
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.execute("SELECT code FROM stocks WHERE is_active=1")
    codes = [r[0] for r in c.fetchall()]
    conn.close()
    
    for i, code in enumerate(codes):
        print(f'[{i+1}/{len(codes)}] {code}')
        # 确定交易所
        symbol = f'{code}.SZ' if code.startswith(('0','3','2')) else f'{code}.SH'
        try:
            klines = fetch_kline_from_eastmoney(symbol, 90)
            if klines:
                saved = save_kline_to_db(code, klines)
                print(f'  → 保存 {saved} 条')
            time.sleep(0.3)
        except Exception as e:
            print(f'  → 失败: {e}')

# 初始化
init_kline_table()

if __name__ == '__main__':
    # 测试
    klines = ensure_kline('301308.SZ', 60)
    print(f'获取到 {len(klines)} 条K线')
    if klines:
        last = klines[-1]
        print(f'最新: {last["date"]} O:{last["open"]} H:{last["high"]} L:{last["low"]} C:{last["close"]}')
