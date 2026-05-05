"""
量化预测系统 - 数据库模块
支持：预测记录、持仓、交易记录、用户配置
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / 'data' / 'quant.db'

def get_conn():
    """获取数据库连接"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """初始化数据库表"""
    conn = get_conn()
    c = conn.cursor()
    
    # 预测记录表
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            name TEXT,
            signal TEXT,
            confidence REAL,
            current_price REAL,
            predictions_5d TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # 持仓表
    c.execute('''
        CREATE TABLE IF NOT EXISTS positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT UNIQUE NOT NULL,
            name TEXT,
            quantity INTEGER DEFAULT 0,
            avg_cost REAL,
            current_price REAL,
            pnl REAL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # 交易记录表
    c.execute('''
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            side TEXT,
            quantity INTEGER,
            price REAL,
            amount REAL,
            traded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # 用户配置表
    c.execute('''
        CREATE TABLE IF NOT EXISTS user_config (
            key TEXT PRIMARY KEY,
            value TEXT,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()
    print('✅ 数据库初始化完成:', DB_PATH)

# ====== 预测记录 ======

def save_prediction(symbol, name, signal, confidence, current_price, predictions_5d):
    """保存预测记录"""
    conn = get_conn()
    c = conn.cursor()
    c.execute('''
        INSERT INTO predictions (symbol, name, signal, confidence, current_price, predictions_5d)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (symbol, name, signal, confidence, current_price, json.dumps(predictions_5d)))
    conn.commit()
    conn.close()

def get_predictions(limit=50, symbol=None, days=7):
    """获取预测历史"""
    conn = get_conn()
    c = conn.cursor()
    
    if symbol:
        c.execute('''
            SELECT * FROM predictions 
            WHERE stock_code = ? 
            ORDER BY created_at DESC 
            LIMIT ?
        ''', (symbol, limit))
    else:
        c.execute('''
            SELECT * FROM predictions 
            ORDER BY created_at DESC 
            LIMIT ?
        ''', (limit,))
    
    rows = c.fetchall()
    conn.close()
    
    return [dict(row) for row in rows]

def clear_predictions():
    """清空预测记录"""
    conn = get_conn()
    c = conn.cursor()
    c.execute('DELETE FROM predictions')
    conn.commit()
    conn.close()

# ====== 持仓 ======

def update_position(symbol, name, quantity, avg_cost, current_price):
    """更新持仓"""
    conn = get_conn()
    c = conn.cursor()
    pnl = (current_price - avg_cost) * quantity
    c.execute('''
        INSERT OR REPLACE INTO positions (stock_code, quantity, avg_cost, current_value, pnl, updated_at)
        VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
    ''', (symbol, quantity, avg_cost, round(current_price * quantity, 2), pnl))
    conn.commit()
    conn.close()

def get_positions():
    """获取所有持仓"""
    conn = get_conn()
    c = conn.cursor()
    c.execute('SELECT * FROM positions WHERE quantity > 0 ORDER BY stock_code')
    rows = c.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_position(symbol):
    """获取单只持仓"""
    conn = get_conn()
    c = conn.cursor()
    c.execute('SELECT * FROM positions WHERE stock_code = ?', (symbol,))
    row = c.fetchone()
    conn.close()
    return dict(row) if row else None

def remove_position(symbol):
    """删除持仓"""
    conn = get_conn()
    c = conn.cursor()
    c.execute('DELETE FROM positions WHERE stock_code = ?', (symbol,))
    conn.commit()
    conn.close()

def clear_positions():
    """清空所有持仓"""
    conn = get_conn()
    c = conn.cursor()
    c.execute('DELETE FROM positions')
    conn.commit()
    conn.close()

# ====== 交易记录 ======

def save_trade(symbol, side, quantity, price):
    """保存交易记录"""
    conn = get_conn()
    c = conn.cursor()
    amount = quantity * price
    c.execute('''
        INSERT INTO trades (symbol, side, quantity, price, amount)
        VALUES (?, ?, ?, ?, ?)
    ''', (symbol, side, quantity, price, amount))
    conn.commit()
    conn.close()

def get_trades(limit=100, symbol=None):
    """获取交易记录"""
    conn = get_conn()
    c = conn.cursor()
    
    if symbol:
        c.execute('''
            SELECT * FROM trades 
            WHERE stock_code = ? 
            ORDER BY traded_at DESC 
            LIMIT ?
        ''', (symbol, limit))
    else:
        c.execute('''
            SELECT * FROM trades 
            ORDER BY traded_at DESC 
            LIMIT ?
        ''', (limit,))
    
    rows = c.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def clear_trades():
    """清空交易记录"""
    conn = get_conn()
    c = conn.cursor()
    c.execute('DELETE FROM trades')
    conn.commit()
    conn.close()

# ====== 用户配置 ======

def set_config(key, value):
    """设置配置"""
    conn = get_conn()
    c = conn.cursor()
    c.execute('''
        INSERT OR REPLACE INTO user_config (key, value, updated_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
    ''', (key, value))
    conn.commit()
    conn.close()

def get_config(key, default=None):
    """获取配置"""
    conn = get_conn()
    c = conn.cursor()
    c.execute('SELECT value FROM user_config WHERE key = ?', (key,))
    row = c.fetchone()
    conn.close()
    return row['value'] if row else default

def get_all_configs():
    """获取所有配置"""
    conn = get_conn()
    c = conn.cursor()
    c.execute('SELECT * FROM user_config')
    rows = c.fetchall()
    conn.close()
    return {row['key']: row['value'] for row in rows}

# ====== 统计 ======

def get_stats():
    """获取统计数据"""
    conn = get_conn()
    c = conn.cursor()
    
    stats = {}
    
    # 预测总数
    c.execute('SELECT COUNT(*) as count FROM predictions')
    stats['total_predictions'] = c.fetchone()['count']
    
    # 持仓总数
    c.execute('SELECT COUNT(*) as count, SUM(pnl) as total_pnl FROM positions WHERE quantity > 0')
    row = c.fetchone()
    stats['total_positions'] = row['count'] or 0
    stats['total_pnl'] = row['total_pnl'] or 0
    
    # 交易总数
    c.execute('SELECT COUNT(*) as count FROM trades')
    stats['total_trades'] = c.fetchone()['count']
    
    conn.close()
    return stats

# 初始化
if __name__ == '__main__':
    init_db()
    print('数据库路径:', DB_PATH)
    print('表已创建:', ['predictions', 'positions', 'trades', 'user_config'])
