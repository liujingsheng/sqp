#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
收益分析模块
计算收益率、夏普比率、最大回撤、胜率等指标
"""

import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent

class PerformanceAnalyzer:
    """收益分析器"""
    
    def __init__(self, trades_file: str = None, positions_file: str = None):
        self.trades_file = PROJECT_ROOT / (trades_file or 'data/trades.json')
        self.positions_file = PROJECT_ROOT / (positions_file or 'data/positions.json')
        self.initial_capital = 1000000
        
        self.trades = self._load_trades()
        self.positions = self._load_positions()
    
    def _load_trades(self) -> List[Dict]:
        """加载交易记录"""
        if self.trades_file.exists():
            with open(self.trades_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    
    def _load_positions(self) -> Dict:
        """加载持仓"""
        if self.positions_file.exists():
            with open(self.positions_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def calculate_total_return(self) -> Dict:
        """计算总收益率"""
        # 计算已实现盈亏（卖出交易）
        realized_pnl = 0
        buy_trades = {}
        
        for trade in self.trades:
            symbol = trade['symbol']
            if trade['action'] == 'BUY':
                if symbol not in buy_trades:
                    buy_trades[symbol] = []
                buy_trades[symbol].append(trade)
            elif trade['action'] == 'SELL':
                # 匹配买入记录（简化：按 FIFO）
                if symbol in buy_trades and len(buy_trades[symbol]) > 0:
                    buy = buy_trades[symbol].pop(0)
                    pnl = (trade['price'] - buy['price']) * trade['quantity']
                    pnl -= trade['commission'] + buy['commission']
                    realized_pnl += pnl
        
        # 计算未实现盈亏（当前持仓）
        unrealized_pnl = sum(pos.get('unrealized_pnl', 0) for pos in self.positions.values())
        
        total_pnl = realized_pnl + unrealized_pnl
        total_return = (total_pnl / self.initial_capital) * 100
        
        return {
            'realized_pnl': round(realized_pnl, 2),
            'unrealized_pnl': round(unrealized_pnl, 2),
            'total_pnl': round(total_pnl, 2),
            'total_return_percent': round(total_return, 2)
        }
    
    def calculate_daily_returns(self) -> List[float]:
        """计算每日收益率（简化版）"""
        if not self.trades:
            return []
        
        # 按日期分组交易
        daily_pnl = {}
        for trade in self.trades:
            date = trade['timestamp'][:10]
            if date not in daily_pnl:
                daily_pnl[date] = 0
            
            if trade['action'] == 'SELL':
                # 卖出产生实际盈亏（简化计算）
                daily_pnl[date] -= trade['commission']
            else:
                daily_pnl[date] -= trade['commission']
        
        # 转换为收益率
        dates = sorted(daily_pnl.keys())
        returns = [daily_pnl[d] / self.initial_capital for d in dates]
        
        return returns
    
    def calculate_sharpe_ratio(self, risk_free_rate: float = 0.03) -> float:
        """计算夏普比率"""
        daily_returns = self.calculate_daily_returns()
        
        if len(daily_returns) < 2:
            return 0.0
        
        # 年化
        avg_return = np.mean(daily_returns) * 252
        std_return = np.std(daily_returns) * np.sqrt(252)
        
        if std_return == 0:
            return 0.0
        
        sharpe = (avg_return - risk_free_rate) / std_return
        return round(sharpe, 2)
    
    def calculate_max_drawdown(self) -> float:
        """计算最大回撤"""
        # 简化：基于交易记录估算
        if not self.trades:
            return 0.0
        
        # 计算累计盈亏曲线
        cumulative = 0
        peak = 0
        max_dd = 0
        
        for trade in sorted(self.trades, key=lambda x: x['timestamp']):
            if trade['action'] == 'SELL':
                # 简化：只考虑卖出时的盈亏
                cumulative -= trade['commission']
            else:
                cumulative -= trade['commission']
            
            if cumulative > peak:
                peak = cumulative
            
            drawdown = (peak - cumulative) / self.initial_capital
            if drawdown > max_dd:
                max_dd = drawdown
        
        return round(max_dd * 100, 2)
    
    def calculate_win_rate(self) -> Dict:
        """计算胜率"""
        wins = 0
        losses = 0
        
        buy_trades = {}
        for trade in self.trades:
            symbol = trade['symbol']
            if trade['action'] == 'BUY':
                if symbol not in buy_trades:
                    buy_trades[symbol] = []
                buy_trades[symbol].append(trade)
            elif trade['action'] == 'SELL':
                if symbol in buy_trades and len(buy_trades[symbol]) > 0:
                    buy = buy_trades[symbol].pop(0)
                    pnl = (trade['price'] - buy['price']) * trade['quantity']
                    if pnl > 0:
                        wins += 1
                    else:
                        losses += 1
        
        total = wins + losses
        win_rate = (wins / total * 100) if total > 0 else 0
        
        return {
            'wins': wins,
            'losses': losses,
            'total_trades': total,
            'win_rate_percent': round(win_rate, 2)
        }
    
    def calculate_profit_loss_ratio(self) -> float:
        """计算盈亏比"""
        buy_trades = {}
        profits = []
        losses = []
        
        for trade in self.trades:
            symbol = trade['symbol']
            if trade['action'] == 'BUY':
                if symbol not in buy_trades:
                    buy_trades[symbol] = []
                buy_trades[symbol].append(trade)
            elif trade['action'] == 'SELL':
                if symbol in buy_trades and len(buy_trades[symbol]) > 0:
                    buy = buy_trades[symbol].pop(0)
                    pnl = (trade['price'] - buy['price']) * trade['quantity']
                    if pnl > 0:
                        profits.append(pnl)
                    else:
                        losses.append(abs(pnl))
        
        avg_profit = np.mean(profits) if profits else 0
        avg_loss = np.mean(losses) if losses else 0
        
        if avg_loss == 0:
            return 0.0
        
        return round(avg_profit / avg_loss, 2)
    
    def get_full_report(self) -> Dict:
        """生成完整分析报告"""
        returns = self.calculate_total_return()
        win_rate = self.calculate_win_rate()
        
        return {
            'total_return': returns,
            'sharpe_ratio': self.calculate_sharpe_ratio(),
            'max_drawdown_percent': self.calculate_max_drawdown(),
            'win_rate': win_rate,
            'profit_loss_ratio': self.calculate_profit_loss_ratio(),
            'total_trades': len(self.trades),
            'current_positions': len(self.positions),
            'report_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }


if __name__ == '__main__':
    analyzer = PerformanceAnalyzer()
    report = analyzer.get_full_report()
    
    print("\n=== 收益分析报告 ===")
    print(f"总盈亏：{report['total_return']['total_pnl']:,.2f} 元")
    print(f"总收益率：{report['total_return']['total_return_percent']:.2f}%")
    print(f"夏普比率：{report['sharpe_ratio']}")
    print(f"最大回撤：{report['max_drawdown_percent']:.2f}%")
    print(f"胜率：{report['win_rate']['win_rate_percent']:.2f}%")
    print(f"盈亏比：{report['profit_loss_ratio']}")
    print(f"总交易数：{report['total_trades']}")
