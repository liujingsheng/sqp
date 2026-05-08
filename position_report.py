#!/usr/bin/env python3
"""
持仓报告生成与推送
用法: python position_report.py [--push]
"""
import sys
import json
import urllib.request
from datetime import datetime

API = 'http://127.0.0.1:18099'

def api(path):
    try:
        with urllib.request.urlopen(f'{API}{path}', timeout=10) as r:
            return json.loads(r.read())
    except Exception as e:
        print(f'[position_report] API 失败: {e}')
        return None

def main():
    now = datetime.now()
    print(f'{"="*50}')
    print(f'  持仓报告 — {now.strftime("%Y-%m-%d %H:%M")}')
    print(f'{"="*50}')

    stats = api('/api/stats')
    if stats:
        print(f'\n📊 账户概览:')
        print(f'  余额: ¥{stats["account_balance"]:,.2f}')
        print(f'  持仓数: {stats["open_positions"]}')
        print(f'  累计盈亏: ¥{stats["total_pnl"]:,.2f}')
        print(f'  总交易: {stats["total_trades"]} 笔')
        print(f'  总预测: {stats["total_predictions"]} 次')

    risk = api('/api/risk/positions')
    if risk:
        alerts = risk.get('stop_alerts', [])
        print(f'\n⚠️ 风控预警: {len(alerts)} 个止损信号')
        for a in alerts:
            print(f'  - {a}')

    health = api('/api/monitor/health')
    if health:
        print(f'\n🖥 系统健康: {health}')

    # 推送标记 (微信推送由外部调度)
    if '--push' in sys.argv:
        print('\n📤 已标记推送（需配合微信推送通道）')

if __name__ == '__main__':
    main()
