#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模拟交易系统 - 入口脚本
支持建仓、查看持仓、生成报告等功能
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime

# 项目根目录
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from position_manager import PositionManager
from performance import PerformanceAnalyzer
from reporter import Reporter


def cmd_buy(args):
    """买入命令"""
    pm = PositionManager()
    result = pm.buy(
        symbol=args.symbol,
        quantity=args.quantity,
        price=args.price if hasattr(args, 'price') and args.price else None,
        reason=args.reason if hasattr(args, 'reason') and args.reason else "手动建仓"
    )
    
    if result['success']:
        print(f"\n✅ {result['message']}")
        print(f"   手续费：{result['commission']:.2f} 元")
        print(f"   交易 ID: {result['trade_id']}")
    else:
        print(f"\n❌ 买入失败：{result['error']}")


def cmd_sell(args):
    """卖出命令"""
    pm = PositionManager()
    result = pm.sell(
        symbol=args.symbol,
        quantity=args.quantity if hasattr(args, 'quantity') and args.quantity else None,
        price=args.price if hasattr(args, 'price') and args.price else None,
        reason=args.reason if hasattr(args, 'reason') and args.reason else "手动卖出"
    )
    
    if result['success']:
        print(f"\n✅ {result['message']}")
        print(f"   手续费：{result['commission']:.2f} 元")
        print(f"   交易 ID: {result['trade_id']}")
    else:
        print(f"\n❌ 卖出失败：{result['error']}")


def cmd_status(args):
    """查看状态命令"""
    pm = PositionManager()
    reporter = Reporter()
    
    status = pm.get_status()
    positions = pm.get_positions_list()
    
    reporter.print_status(status, positions)


def cmd_report(args):
    """生成报告命令"""
    pm = PositionManager()
    analyzer = PerformanceAnalyzer()
    reporter = Reporter()
    
    status = pm.get_status()
    positions = pm.get_positions_list()
    trades = pm.get_trades_list(limit=100)
    performance = analyzer.get_full_report()
    
    report = reporter.generate_daily_report(status, positions, trades, performance)
    print("\n" + report)


def cmd_auto_build(args):
    """自动建仓（基于预测结果）"""
    print("🤖 自动建仓模式...")
    
    # TODO: 集成预测系统
    # 从预测结果中获取推荐股票
    # 自动执行建仓
    
    print("⏳ 预测系统集成中...")
    pm = PositionManager()
    status = pm.get_status()
    print(f"当前可用资金：{status['cash']:,.2f} 元")


def cmd_check_risk(args):
    """检查风控"""
    pm = PositionManager()
    
    print("\n🔍 检查止损条件...")
    stop_loss = pm.check_stop_loss()
    if stop_loss:
        print(f"⚠️ 发现 {len(stop_loss)} 只股票触发止损:")
        for item in stop_loss:
            print(f"   - {item['symbol']}: {item['pnl_percent']:.2f}%")
    else:
        print("✅ 无止损触发")
    
    print("\n🎯 检查止盈条件...")
    take_profit = pm.check_take_profit()
    if take_profit:
        print(f"🎉 发现 {len(take_profit)} 只股票触发止盈:")
        for item in take_profit:
            print(f"   - {item['symbol']}: {item['pnl_percent']:.2f}%")
    else:
        print("✅ 无止盈触发")


def main():
    parser = argparse.ArgumentParser(description='📈 股票量化模拟交易系统')
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # buy 命令
    buy_parser = subparsers.add_parser('buy', help='买入股票')
    buy_parser.add_argument('--symbol', required=True, help='股票代码 (如 600519.SH)')
    buy_parser.add_argument('--quantity', type=int, required=True, help='数量 (股)')
    buy_parser.add_argument('--price', type=float, help='价格 (可选，默认最新价)')
    buy_parser.add_argument('--reason', help='买入原因')
    buy_parser.set_defaults(func=cmd_buy)
    
    # sell 命令
    sell_parser = subparsers.add_parser('sell', help='卖出股票')
    sell_parser.add_argument('--symbol', required=True, help='股票代码')
    sell_parser.add_argument('--quantity', type=int, help='数量 (可选，默认清仓)')
    sell_parser.add_argument('--price', type=float, help='价格')
    sell_parser.add_argument('--reason', help='卖出原因')
    sell_parser.set_defaults(func=cmd_sell)
    
    # status 命令
    status_parser = subparsers.add_parser('status', help='查看持仓状态')
    status_parser.set_defaults(func=cmd_status)
    
    # report 命令
    report_parser = subparsers.add_parser('report', help='生成日报')
    report_parser.set_defaults(func=cmd_report)
    
    # auto-build 命令
    auto_parser = subparsers.add_parser('auto-build', help='自动建仓')
    auto_parser.set_defaults(func=cmd_auto_build)
    
    # check-risk 命令
    risk_parser = subparsers.add_parser('check-risk', help='检查风控')
    risk_parser.set_defaults(func=cmd_check_risk)
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    args.func(args)


if __name__ == '__main__':
    main()
