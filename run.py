#!/usr/bin/env python3
"""
统一调度入口 — 替代缺失的各个独立脚本
用法: python run.py [morning|closing|trade|rebalance|review]
"""
import sys
import os
import subprocess
from pathlib import Path

BASE = Path(__file__).parent
VENV_PYTHON = BASE / 'venv' / 'bin' / 'python'
API = 'http://127.0.0.1:18099'
KMP = {'KMP_DUPLICATE_LIB_OK': 'TRUE'}

def _run(script: str, *args):
    env = {**os.environ, **KMP}
    cmd = [str(VENV_PYTHON), str(BASE / script)] + list(args)
    subprocess.run(cmd, env=env)

def _api_get(path: str):
    import urllib.request, json
    try:
        with urllib.request.urlopen(f'{API}{path}') as r:
            return json.loads(r.read())
    except Exception as e:
        print(f'[run.py] API 调用失败: {e}')
        return None

def do_morning():
    print('[run.py] 开盘预测...')
    _run('run_morning_report.py')

def do_closing():
    print('[run.py] 收盘预测...')
    _run('run_closing_report.py')

def do_review():
    print('[run.py] 每日复盘...')
    _run('run_review_report.py')

def do_trade():
    print('[run.py] 自动交易检查...')
    result = _api_get('/api/risk/positions')
    if result:
        alerts = result.get('stop_alerts', [])
        print(f'  持仓数: {result.get("total_positions", 0)}, 止损预警: {len(alerts)}')
        for a in alerts:
            print(f'  ⚠️ 止损信号: {a}')

def do_rebalance():
    print('[run.py] 盘后调仓检查...')
    stats = _api_get('/api/stats')
    if stats:
        print(f'  总资产: {stats.get("account_balance", 0):.2f}')
        print(f'  持仓数: {stats.get("open_positions", 0)}')
        print(f'  累计盈亏: {stats.get("total_pnl", 0):.2f}')
    health = _api_get('/api/monitor/health')
    if health:
        print(f'  系统健康: {health}')

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    cmd = sys.argv[1]
    actions = {
        'morning': do_morning,
        'closing': do_closing,
        'trade': do_trade,
        'rebalance': do_rebalance,
        'review': do_review,
    }
    if cmd in actions:
        actions[cmd]()
    else:
        print(f'未知命令: {cmd}. 可选: {" / ".join(actions.keys())}')
        sys.exit(1)
