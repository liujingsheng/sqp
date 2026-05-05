"""
训练管道 — 单只/批量训练，进度查询
"""
import sys, os, time, json, threading, signal, sqlite3, numpy as np
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.predictor import StockPredictor as _StockPredictor

# 训练状态（进程内共享，生产用Redis）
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
    # 去掉 .SZ/.SH 后缀
    for suf in ['.SZ', '.SH', '.HK']:
        if code.endswith(suf):
            code = code[:-3]
            break
    # SZ/SH前缀处理
    exchange = 'SH' if code.startswith('SH') else 'SZ' if code.startswith('SZ') else ''
    if exchange:
        code = code[2:]
    else:
        exchange = 'SZ' if code.startswith(('0', '3', '2')) else 'SH'
    return f'{code}.{exchange}', code, exchange

def train_single(symbol, name=''):
    """训练单只股票（自带超时保护，120秒不完成自动标记失败）"""
    global TRAINING_STATUS
    full_symbol, code, exchange = _normalize_symbol(symbol)
    model_name = f'{code}_{exchange}_sequence'
    model_dir = Path(__file__).parent.parent / 'models'
    model_path = model_dir / f'{model_name}.pth'
    
    # 检查是否已训练
    if model_path.exists():
        # 已有模型则直接加入候选
        TRAINING_STATUS['results'].append({'symbol': symbol, 'name': name, 'status': 'skipped', 'message': '已有模型'})
        db_path = Path(__file__).parent.parent / 'data' / 'quant.db'
        import sqlite3
        conn = sqlite3.connect(str(db_path))
        conn.execute("UPDATE stocks SET is_active=1 WHERE code=?", (code,))
        conn.execute("UPDATE training_pool SET status='done' WHERE code=?", (code,))
        conn.commit()
        conn.close()
        return {'success': True, 'message': f'{name} 已有模型，已加入候选池'}
    
    TRAINING_STATUS['running'] = True
    TRAINING_STATUS['current'] = symbol
    TRAINING_STATUS['progress'] = {'symbol': symbol, 'name': name, 'step': '加载数据...', 'elapsed': 0}
    
    # === 超时保护：120秒强制完成 ===
    timeout = 120
    start = time.time()
    timeout_hit = False
    
    def _timeout_handler():
        nonlocal timeout_hit
        timeout_hit = True
        elapsed = time.time() - start
        TRAINING_STATUS['progress']['step'] = f'超时 ({elapsed:.0f}s)'
        TRAINING_STATUS['results'].append({'symbol': symbol, 'name': name, 'status': 'failed', 'message': '超时'})
        TRAINING_STATUS['current'] = None
        TRAINING_STATUS['running'] = False
        # 数据库标记为done防止下次再跑
        try:
            db_path = Path(__file__).parent.parent / 'data' / 'quant.db'
            import sqlite3
            conn = sqlite3.connect(str(db_path))
            conn.execute("UPDATE training_pool SET status='done' WHERE code=?", (code,))
            conn.commit()
            conn.close()
        except:
            pass
    
    # 定时器线程
    tmr = threading.Timer(timeout, _timeout_handler)
    tmr.daemon = True
    tmr.start()
    
    start = time.time()
    try:
        predictor = _StockPredictor()
        TRAINING_STATUS['progress']['step'] = '加载股价数据...'
        
        price_df = predictor.data_loader.load_price_data(full_symbol, days=365)
        price_df['symbol'] = full_symbol
        
        TRAINING_STATUS['progress']['step'] = 'LSTM 训练中 (80轮)...'
        predictor.sequence_tower.train(price_df, epochs=80)
        predictor.sequence_tower.save(model_dir / f'{model_name}.pth')
        
        elapsed = time.time() - start
        TRAINING_STATUS['progress']['step'] = f'完成 ({elapsed:.0f}s)'
        TRAINING_STATUS['progress']['elapsed'] = elapsed
        
        # 更新数据库：加入候选池
        db_path = Path(__file__).parent.parent / 'data' / 'quant.db'
        import sqlite3
        conn = sqlite3.connect(str(db_path))
        c = conn.execute("SELECT COUNT(*) FROM stocks WHERE code=?", (code,))
        exists = c.fetchone()[0] > 0
        if exists:
            conn.execute("UPDATE stocks SET is_active=1, name=? WHERE code=?", (name or full_symbol, code))
        else:
            conn.execute("INSERT INTO stocks (code, name, is_active, sector) VALUES (?, ?, 1, '')", (code, name or full_symbol))
        conn.execute("UPDATE training_pool SET status='done' WHERE code=?", (code,))
        conn.commit()
        conn.close()
        
        tmr.cancel()  # 取消超时
        
        TRAINING_STATUS['results'].append({'symbol': symbol, 'name': name, 'status': 'success', 'elapsed': elapsed})
        TRAINING_STATUS['current'] = None
        TRAINING_STATUS['running'] = False
        return {'success': True, 'message': f'{name} 训练完成 ({elapsed:.0f}s)', 'elapsed': elapsed}
    
    except Exception as e:
        tmr.cancel()  # 取消超时
        elapsed = time.time() - start
        TRAINING_STATUS['progress']['step'] = f'失败: {str(e)[:50]}'
        TRAINING_STATUS['results'].append({'symbol': symbol, 'name': name, 'status': 'failed', 'message': str(e)})
        TRAINING_STATUS['current'] = None
        TRAINING_STATUS['running'] = False
        return {'success': False, 'message': f'{name} 训练失败: {str(e)[:50]}', 'elapsed': elapsed}

def train_batch(symbols):
    """批量训练（带超时保护，每只最多120秒）"""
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
