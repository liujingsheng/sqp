#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
建仓计划管理系统
制定建仓计划，存储到数据库，开盘时间自动执行
"""

import json
import sqlite3
import sys
from pathlib import Path
from datetime import datetime, time
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

@dataclass
class BuildPlan:
    """建仓计划数据类"""
    plan_id: str
    symbol: str
    name: str
    target_quantity: int
    target_price: float
    max_price: float  # 最高买入价
    min_price: float  # 最低买入价
    priority: int  # 1-5，1 最高
    reason: str
    status: str  # pending, executing, completed, cancelled
    created_at: str
    execute_at: str  # 计划执行时间
    actual_price: float = 0.0
    actual_quantity: int = 0
    executed_at: str = ""
    notes: str = ""


class BuildPlanner:
    """建仓计划管理器"""
    
    def __init__(self, db_path: str = None):
        self.db_path = db_path or PROJECT_ROOT / 'data' / 'build_plans.db'
        self._init_db()
    
    def _get_conn(self) -> sqlite3.Connection:
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_db(self):
        """初始化数据库"""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS build_plans (
                plan_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                name TEXT,
                target_quantity INTEGER,
                target_price REAL,
                max_price REAL,
                min_price REAL,
                priority INTEGER,
                reason TEXT,
                status TEXT DEFAULT 'pending',
                created_at TEXT,
                execute_at TEXT,
                actual_price REAL DEFAULT 0,
                actual_quantity INTEGER DEFAULT 0,
                executed_at TEXT DEFAULT '',
                notes TEXT DEFAULT ''
            )
        ''')
        
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_status ON build_plans(status)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_priority ON build_plans(priority)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_execute_at ON build_plans(execute_at)')
        
        conn.commit()
        conn.close()
    
    def _generate_plan_id(self) -> str:
        """生成计划 ID"""
        import random
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        suffix = random.randint(1000, 9999)
        return f"BP{timestamp}{suffix}"
    
    def create_plan(self, symbol: str, name: str, target_quantity: int, 
                    target_price: float, priority: int = 3,
                    reason: str = "", execute_at: str = None) -> BuildPlan:
        """
        创建建仓计划
        
        Args:
            symbol: 股票代码
            name: 股票名称
            target_quantity: 目标数量（股）
            target_price: 目标价格
            priority: 优先级 1-5
            reason: 建仓理由
            execute_at: 计划执行时间 (格式：YYYY-MM-DD HH:MM:SS)
        
        Returns:
            BuildPlan 对象
        """
        plan_id = self._generate_plan_id()
        created_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # 默认执行时间为下一个交易日 9:30
        if execute_at is None:
            execute_at = self._next_trading_time()
        
        # 价格区间 ±5%
        max_price = round(target_price * 1.05, 2)
        min_price = round(target_price * 0.95, 2)
        
        plan = BuildPlan(
            plan_id=plan_id,
            symbol=symbol,
            name=name,
            target_quantity=target_quantity,
            target_price=target_price,
            max_price=max_price,
            min_price=min_price,
            priority=priority,
            reason=reason,
            status='pending',
            created_at=created_at,
            execute_at=execute_at
        )
        
        self._save_plan(plan)
        print(f"📋 创建建仓计划：{name}({symbol}) {target_quantity}股 @ {target_price:.2f}元")
        return plan
    
    def _save_plan(self, plan: BuildPlan):
        """保存计划到数据库"""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO build_plans 
            (plan_id, symbol, name, target_quantity, target_price, max_price, min_price,
             priority, reason, status, created_at, execute_at, actual_price, actual_quantity, executed_at, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            plan.plan_id, plan.symbol, plan.name, plan.target_quantity, plan.target_price,
            plan.max_price, plan.min_price, plan.priority, plan.reason, plan.status,
            plan.created_at, plan.execute_at, plan.actual_price, plan.actual_quantity,
            plan.executed_at, plan.notes
        ))
        
        conn.commit()
        conn.close()
    
    def get_pending_plans(self, limit: int = 10) -> List[BuildPlan]:
        """获取待执行的建仓计划（按优先级排序）"""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM build_plans 
            WHERE status = 'pending' 
            ORDER BY priority ASC, execute_at ASC 
            LIMIT ?
        ''', (limit,))
        
        plans = [BuildPlan(**dict(row)) for row in cursor.fetchall()]
        conn.close()
        return plans
    
    def get_plan(self, plan_id: str) -> Optional[BuildPlan]:
        """获取单个计划"""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM build_plans WHERE plan_id = ?', (plan_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return BuildPlan(**dict(row))
        return None
    
    def get_all_plans(self, status: str = None) -> List[BuildPlan]:
        """获取所有计划"""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        if status:
            cursor.execute('SELECT * FROM build_plans WHERE status = ? ORDER BY created_at DESC', (status,))
        else:
            cursor.execute('SELECT * FROM build_plans ORDER BY created_at DESC')
        
        plans = [BuildPlan(**dict(row)) for row in cursor.fetchall()]
        conn.close()
        return plans
    
    def update_plan_status(self, plan_id: str, status: str, 
                           actual_price: float = None, 
                           actual_quantity: int = None,
                           notes: str = None) -> bool:
        """更新计划状态"""
        plan = self.get_plan(plan_id)
        if not plan:
            return False
        
        if actual_price is not None:
            plan.actual_price = actual_price
        if actual_quantity is not None:
            plan.actual_quantity = actual_quantity
        if notes is not None:
            plan.notes = notes
        
        plan.status = status
        if status == 'completed':
            plan.executed_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        self._save_plan(plan)
        print(f"📝 更新计划 {plan_id}: {status}")
        return True
    
    def cancel_plan(self, plan_id: str) -> bool:
        """取消计划"""
        return self.update_plan_status(plan_id, 'cancelled')
    
    def delete_plan(self, plan_id: str) -> bool:
        """删除计划"""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute('DELETE FROM build_plans WHERE plan_id = ?', (plan_id,))
        conn.commit()
        conn.close()
        return True
    
    def clear_completed(self, days_ago: int = 7) -> int:
        """清理已完成的历史计划"""
        from datetime import timedelta
        cutoff = (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d %H:%M:%S')
        
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM build_plans WHERE status = 'completed' AND executed_at < ?", (cutoff,))
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        return deleted
    
    def _next_trading_time(self) -> str:
        """计算下一个交易日开盘时间"""
        now = datetime.now()
        
        # 如果是周末，延后到周一
        if now.weekday() >= 5:
            days_to_monday = 7 - now.weekday()
            next_day = now.replace(hour=9, minute=30, second=0, microsecond=0)
            from datetime import timedelta
            next_day = next_day + timedelta(days=days_to_monday)
        else:
            # 工作日
            if now.hour < 9 or (now.hour == 9 and now.minute < 30):
                # 还没到开盘时间，今天
                next_day = now.replace(hour=9, minute=30, second=0, microsecond=0)
            elif now.hour >= 15:
                # 已经收盘，明天
                from datetime import timedelta
                next_day = now.replace(hour=9, minute=30, second=0, microsecond=0) + timedelta(days=1)
                # 如果明天是周末，延后到周一
                if next_day.weekday() >= 5:
                    next_day = next_day + timedelta(days=(7 - next_day.weekday()))
            else:
                # 交易时间内，下一个计划默认明天
                from datetime import timedelta
                next_day = now.replace(hour=9, minute=30, second=0, microsecond=0) + timedelta(days=1)
        
        return next_day.strftime('%Y-%m-%d %H:%M:%S')
    
    def get_summary(self) -> Dict:
        """获取建仓计划摘要"""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        summary = {}
        
        # 按状态统计
        cursor.execute('SELECT status, COUNT(*) as count FROM build_plans GROUP BY status')
        summary['by_status'] = {row['status']: row['count'] for row in cursor.fetchall()}
        
        # 按优先级统计待执行
        cursor.execute('''
            SELECT priority, COUNT(*) as count FROM build_plans 
            WHERE status = 'pending' GROUP BY priority
        ''')
        summary['pending_by_priority'] = {row['priority']: row['count'] for row in cursor.fetchall()}
        
        # 总计划资金
        cursor.execute('''
            SELECT SUM(target_quantity * target_price) as total 
            FROM build_plans WHERE status = 'pending'
        ''')
        row = cursor.fetchone()
        summary['pending_capital'] = row['total'] or 0
        
        conn.close()
        return summary
    
    def export_plans(self, format: str = 'json') -> str:
        """导出建仓计划"""
        plans = self.get_all_plans()
        
        if format == 'json':
            return json.dumps([asdict(p) for p in plans], ensure_ascii=False, indent=2)
        elif format == 'markdown':
            md = "## 建仓计划列表\n\n"
            md += "| 代码 | 名称 | 数量 | 目标价 | 优先级 | 状态 | 理由 |\n"
            md += "|------|------|------|--------|--------|------|------|\n"
            for p in plans:
                md += f"| {p.symbol} | {p.name} | {p.target_quantity} | {p.target_price:.2f} | {p.priority} | {p.status} | {p.reason} |\n"
            return md
        else:
            raise ValueError(f"Unsupported format: {format}")


if __name__ == '__main__':
    # 测试
    planner = BuildPlanner()
    
    print("\n=== 建仓计划系统测试 ===")
    summary = planner.get_summary()
    print(f"待执行计划：{summary['by_status'].get('pending', 0)} 个")
    print(f"待用资金：{summary['pending_capital']:,.2f} 元")
