"""
训练管道 v5.1 — 单只/批量训练，进度查询
修复：定时器清理、数据库连接管理
"""
import sys, os, time, json, threading, signal, sqlite3, numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from contextlib import contextmanager

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.predictor import StockPredictor as _StockPredictor

# ====== 配置 ======
DB_PATH = Path(__file__).parent.parent / 'data' / 'quant.db'
MODELS_DIR = Path(__file__).parent.parent / 'models'
TRAIN_TIMEOUT = int(os.getenv('TRAIN_TIMEOUT', '120'))  # 训练超时秒数

# ====== 数据库连接管理 ======
@contextmanager
def get_db_connection():
    """数据库连接上下文管理器 - 确保异常时也关闭连接"""
    conn = None
    try:
        conn = sqlite3.connect(str(DB_PATH))
        conn.execute("PRAGMA wal_autocheckpoint=1000")
        yield conn
    finally:
        if conn:
            conn.close()

# ====== 训练状态（进程内共享，生产用 Redis） ======
TRAINING_STATUS = {
    'running': False,
    'queue': [],
    'current': None,
    'progress': {'symbol': '', 'name': '', 'step': '', 'elapsed': 0, 'total': 0, 'done': 0, 'failed': 0},
    'results': []
}

def _normalize_symbol(code):
    """标准化股票代码为 batch_train 格式"""
    code = code.upper().strip()
    for suf in ['.SZ', '.SH', '.HK']:
        if code.endswith(suf):
            code = code[:-3]
            break
    exchange = 'SH' if code.startswith('SH') else 'SZ' if code.startswith('SZ') else ''
    if exchange:
        code = code[2:]
    else:
        exchange = 'SZ' if code.startswith(('0', '3', '2')) else 'SH'
    return f'{code}.{exchange}', code, exchange

def train_single(symbol, name=''):
    """训练单只股票（自带超时保护，默认 120 秒不完成自动标记失败）"""
    global TRAINING_STATUS
    full_symbol, code, exchange = _normalize_symbol(symbol)
    model_name = f'{code}_{exchange}_sequence'
    model_path = MODELS_DIR / f'{model_name}.pth'
    
    # 检查是否已训练
    if model_path.exists():
        TRAINING_STATUS['results'].append({'symbol': symbol, 'name': name, 'status': 'skipped', 'message': '已有模型'})
        try:
            with get_db_connection() as conn:
                conn.execute("UPDATE stocks SET is_active=1 WHERE code=?", (code,))
                conn.execute("UPDATE training_pool SET status='done' WHERE code=?", (code,))
        except Exception as e:
            print(f"数据库更新失败：{e}")
        return {'success': True, 'message': f'{name} 已有模型，已加入候选池'}
    
    TRAINING_STATUS['running'] = True
    TRAINING_STATUS['current'] = symbol
    TRAINING_STATUS['progress'] = {'symbol': symbol, 'name': name, 'step': '加载数据...', 'elapsed': 0}
    
    # === 超时保护 ===
    start = time.time()
    timeout_hit = False
    tmr = None  # 定时器引用，用于清理
    
    def _timeout_handler():
        nonlocal timeout_hit
        timeout_hit = True
        elapsed = time.time() - start
        TRAINING_STATUS['progress']['step'] = f'超时 ({elapsed:.0f}s)'
        TRAINING_STATUS['results'].append({'symbol': symbol, 'name': name, 'status': 'failed', 'message': '超时'})
        TRAINING_STATUS['current'] = None
        TRAINING_STATUS['running'] = False
        try:
            with get_db_connection() as conn:
                conn.execute("UPDATE training_pool SET status='done' WHERE code=?", (code,))
        except Exception as e:
            print(f"超时处理数据库更新失败：{e}")
    
    # 定时器线程 - 非 daemon 确保清理能执行
    tmr = threading.Timer(TRAIN_TIMEOUT, _timeout_handler)
    tmr.daemon = False
    tmr.start()
    
    start = time.time()
    try:
        predictor = _StockPredictor()
        TRAINING_STATUS['progress']['step'] = '加载股价数据...'
        
        price_df = predictor.data_loader.load_price_data(full_symbol, days=365)
        price_df['symbol'] = full_symbol
        
        # V5.4: 训练轮数优化 80→120
        epochs = 200  # V6.0: 120→200 (+67%)
        TRAINING_STATUS['progress']['step'] = f'LSTM 训练中 ({epochs}轮)...'
        predictor.sequence_tower.train(price_df, epochs=epochs)
        predictor.sequence_tower.save(MODELS_DIR / f'{model_name}.pth')
        
        elapsed = time.time() - start
        TRAINING_STATUS['progress']['step'] = f'完成 ({elapsed:.0f}s)'
        TRAINING_STATUS['progress']['elapsed'] = elapsed
        
        # 更新数据库：加入候选池
        with get_db_connection() as conn:
            c = conn.execute("SELECT COUNT(*) FROM stocks WHERE code=?", (code,))
            exists = c.fetchone()[0] > 0
            if exists:
                conn.execute("UPDATE stocks SET is_active=1, name=? WHERE code=?", (name or full_symbol, code))
            else:
                conn.execute("INSERT INTO stocks (code, name, is_active, sector) VALUES (?, ?, 1, '')", (code, name or full_symbol))
            conn.execute("UPDATE training_pool SET status='done' WHERE code=?", (code,))
        
        tmr.cancel()  # 取消超时定时器
        
        TRAINING_STATUS['results'].append({'symbol': symbol, 'name': name, 'status': 'success', 'elapsed': elapsed})
        TRAINING_STATUS['current'] = None
        TRAINING_STATUS['running'] = False
        return {'success': True, 'message': f'{name} 训练完成 ({elapsed:.0f}s)', 'elapsed': elapsed}
    
    except Exception as e:
        if tmr:
            tmr.cancel()
        elapsed = time.time() - start
        TRAINING_STATUS['progress']['step'] = f'失败：{str(e)[:50]}'
        TRAINING_STATUS['results'].append({'symbol': symbol, 'name': name, 'status': 'failed', 'message': str(e)})
        TRAINING_STATUS['current'] = None
        TRAINING_STATUS['running'] = False
        return {'success': False, 'message': f'{name} 训练失败：{str(e)[:50]}', 'elapsed': elapsed}

def train_batch(symbols):
    """批量训练（带超时保护，每只最多 120 秒）"""
    global TRAINING_STATUS
    results = []
    total = len(symbols)
    done = 0
    failed = 0
    
    TRAINING_STATUS['queue'] = symbols
    TRAINING_STATUS['progress']['total'] = total
    TRAINING_STATUS['progress']['done'] = 0
    TRAINING_STATUS['progress']['failed'] = 0
    
    for idx, item in enumerate(symbols):
        symbol = item['code'] if isinstance(item, dict) else item
        name = item.get('name', '') if isinstance(item, dict) else ''
        
        result = train_single(symbol, name)
        results.append(result)
        
        if result.get('success'):
            done += 1
        else:
            failed += 1
        
        TRAINING_STATUS['progress']['done'] = done
        TRAINING_STATUS['progress']['failed'] = failed
    
    TRAINING_STATUS['running'] = False
    TRAINING_STATUS['queue'] = []
    return {'success': True, 'total': total, 'done': done, 'failed': failed, 'results': results}

def get_status():
    """获取训练状态"""
    global TRAINING_STATUS
    return TRAINING_STATUS
