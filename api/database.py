"""
Phase 1: 数据库模型 - SQLite
"""
import sqlite3
import json
import os
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, List, Dict

DB_DIR = Path(__file__).parent.parent / 'data'
DB_PATH = DB_DIR / 'quant.db'


def get_db() -> sqlite3.Connection:
    """获取数据库连接"""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    """初始化数据库表"""
    conn = get_db()
    cursor = conn.cursor()

    # 股票池
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS stocks (
            code TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            sector TEXT DEFAULT '',
            market TEXT DEFAULT 'A',
            is_active INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 预测记录
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            stock_code TEXT NOT NULL,
            signal TEXT NOT NULL,
            confidence REAL NOT NULL,
            current_price REAL,
            predicted_5d_price REAL,
            predicted_return_5d REAL,
            transformer_conf REAL DEFAULT 0,
            factor_value REAL DEFAULT 0,
            factor_momentum REAL DEFAULT 0,
            factor_quality REAL DEFAULT 0,
            factor_sentiment REAL DEFAULT 0,
            predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            actual_price REAL,
            actual_return_5d REAL,
            was_accurate INTEGER,
            FOREIGN KEY (stock_code) REFERENCES stocks(code)
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_pred_stock_time ON predictions(stock_code, predicted_at DESC)")

    # 持仓
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            stock_code TEXT NOT NULL,
            quantity INTEGER NOT NULL DEFAULT 0,
            avg_cost REAL NOT NULL DEFAULT 0,
            current_value REAL DEFAULT 0,
            pnl REAL DEFAULT 0,
            pnl_pct REAL DEFAULT 0,
            stop_loss REAL,
            take_profit REAL,
            opened_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (stock_code) REFERENCES stocks(code)
        )
    """)

    # 交易记录
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            stock_code TEXT NOT NULL,
            side TEXT CHECK(side IN ('buy','sell')) NOT NULL,
            quantity INTEGER NOT NULL,
            price REAL NOT NULL,
            total REAL NOT NULL,
            fee REAL DEFAULT 0,
            note TEXT,
            traded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (stock_code) REFERENCES stocks(code)
        )
    """)

    # 模拟账户
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS account (
            id INTEGER PRIMARY KEY CHECK(id=1),
            initial_balance REAL NOT NULL DEFAULT 100000,
            current_balance REAL NOT NULL DEFAULT 100000,
            total_deposits REAL DEFAULT 0,
            total_withdrawals REAL DEFAULT 0,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 系统状态
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS system_status (
            key TEXT PRIMARY KEY,
            value TEXT,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 初始化账户
    cursor.execute("SELECT COUNT(*) FROM account")
    if cursor.fetchone()[0] == 0:
        cursor.execute("INSERT INTO account (initial_balance, current_balance) VALUES (100000, 100000)")

    # 插入股票池
    stock_pool_path = Path(__file__).parent.parent / 'stock_pool.json'
    if stock_pool_path.exists():
        import json as j
        with open(stock_pool_path) as f:
            pool_data = j.load(f).get('watchlist', [])
        for s in pool_data:
            cursor.execute("""
                INSERT OR IGNORE INTO stocks (code, name, sector)
                VALUES (?, ?, ?)
            """, (s['symbol'], s['name'], s.get('sector', '')))

    conn.commit()
    conn.close()
    print(f"✅ 数据库初始化完成: {DB_PATH}")


if __name__ == '__main__':
    init_db()
