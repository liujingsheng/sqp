#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
报告生成模块
生成日报、周报、月报
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List

PROJECT_ROOT = Path(__file__).parent.parent

class Reporter:
    """报告生成器"""
    
    def __init__(self):
        self.report_dir = PROJECT_ROOT / 'reports' / 'daily'
        self.report_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_daily_report(self, status: Dict, positions: List[Dict], trades: List[Dict], performance: Dict) -> str:
        """生成日报"""
        today = datetime.now().strftime('%Y-%m-%d')
        
        report = f"""# 📊 模拟交易日报 - {today}

## 【账户概览】
- **总资产**: {status['total_assets']:,.2f} 元
- **可用资金**: {status['cash']:,.2f} 元
- **持仓市值**: {status['market_value']:,.2f} 元
- **当日收益**: {status['total_pnl']:,.2f} 元 ({status['pnl_percent']:.2f}%)
- **累计收益**: {status['total_pnl']:,.2f} 元 ({status['pnl_percent']:.2f}%)

## 【持仓明细】
"""
        
        if positions:
            report += "\n| 股票代码 | 股票名称 | 持仓 | 成本价 | 现价 | 盈亏 |\n"
            report += "|----------|----------|------|--------|------|------|\n"
            
            for pos in positions:
                symbol = pos['symbol']
                # 获取股票名称（简化）
                name = self._get_stock_name(symbol)
                report += f"| {symbol} | {name} | {pos['quantity']} 股 | {pos['avg_cost']:.2f} | {pos['current_price']:.2f} | {pos['pnl_percent']:+.2f}% |\n"
        else:
            report += "\n*暂无持仓*\n"
        
        report += "\n## 【当日交易】\n"
        
        today_trades = [t for t in trades if t['timestamp'].startswith(today)]
        if today_trades:
            for trade in today_trades:
                action = "🟢 买入" if trade['action'] == 'BUY' else "🔴 卖出"
                report += f"- {action} {trade['symbol']} {trade['quantity']} 股 @ {trade['price']:.2f} 元\n"
        else:
            report += "*今日无交易*\n"
        
        report += f"""
## 【绩效指标】
- **夏普比率**: {performance.get('sharpe_ratio', 'N/A')}
- **最大回撤**: {performance.get('max_drawdown_percent', 'N/A')}%
- **胜率**: {performance.get('win_rate', {}).get('win_rate_percent', 'N/A')}%
- **盈亏比**: {performance.get('profit_loss_ratio', 'N/A')}

## 【风控状态】
- **仓位**: {status['market_value'] / status['total_assets'] * 100:.1f}%
- **持仓数量**: {status['position_count']} 只

---
*报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        # 保存报告
        report_file = self.report_dir / f"daily_report_{today}.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"✅ 日报已保存：{report_file}")
        return report
    
    def _get_stock_name(self, symbol: str) -> str:
        """获取股票名称（简化映射）"""
        name_map = {
            '600519.SH': '贵州茅台',
            '000858.SZ': '五粮液',
            '601318.SH': '中国平安',
            '600036.SH': '招商银行',
            '000333.SZ': '美的集团',
            '002415.SZ': '海康威视',
            '600276.SH': '恒瑞医药',
            '000651.SZ': '格力电器',
            '00700.HK': '腾讯控股',
            '09988.HK': '阿里巴巴',
            '688449.SH': '联芸科技',
            '301308.SZ': '江波龙'
        }
        return name_map.get(symbol, '未知')
    
    def print_status(self, status: Dict, positions: List[Dict]):
        """打印实时状态到控制台"""
        print("\n" + "="*50)
        print("📈 模拟持仓实时状态")
        print("="*50)
        print(f"💰 总资产：    {status['total_assets']:>12,.2f} 元")
        print(f"💵 可用资金：  {status['cash']:>12,.2f} 元")
        print(f"📊 持仓市值：  {status['market_value']:>12,.2f} 元")
        print(f"📉 累计盈亏：  {status['total_pnl']:>12,.2f} 元 ({status['pnl_percent']:+.2f}%)")
        print(f"📦 持仓数量：  {status['position_count']} 只")
        print("="*50)
        
        if positions:
            print("\n【持仓明细】")
            print("-"*50)
            for pos in positions:
                name = self._get_stock_name(pos['symbol'])
                pnl_symbol = "🟢" if pos['pnl_percent'] > 0 else "🔴" if pos['pnl_percent'] < 0 else "⚪"
                print(f"{pnl_symbol} {pos['symbol']} {name}")
                print(f"   持仓：{pos['quantity']} 股 | 成本：{pos['avg_cost']:.2f} | 现价：{pos['current_price']:.2f}")
                print(f"   盈亏：{pos['unrealized_pnl']:+,.2f} 元 ({pos['pnl_percent']:+.2f}%)")
        else:
            print("\n*暂无持仓*")
        
        print("="*50)


if __name__ == '__main__':
    # 测试
    reporter = Reporter()
    print("Reporter 模块加载成功")
