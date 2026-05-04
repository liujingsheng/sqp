#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
持仓管理系统 - 核心模块
支持建仓、加仓、减仓、清仓、持仓追踪、盈亏计算
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import pandas as pd

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

class PositionManager:
    """持仓管理器"""
    
    def __init__(self, config_file: str = None):
        self.config = self._load_config(config_file)
        self.positions_file = PROJECT_ROOT / self.config['data']['positions_file']
        self.trades_file = PROJECT_ROOT / self.config['data']['trades_file']
        
        # 初始化账户
        self.initial_capital = self.config['simulation']['initial_capital']
        self.cash = self.initial_capital  # 可用资金
        
        # 加载持仓和交易记录
        self.positions = self._load_positions()
        self.trades = self._load_trades()
        
        # 更新持仓市值和盈亏
        self._update_positions()
    
    def _load_config(self, config_file: str) -> Dict:
        """加载配置文件"""
        import yaml
        config_path = PROJECT_ROOT / (config_file or 'config_simulation.yaml')
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        # 默认配置
        return {
            'simulation': {
                'initial_capital': 1000000,
                'commission_rate': 0.0003,
                'stamp_duty': 0.001,
                'min_commission': 5
            },
            'position': {
                'max_single_position': 0.20,
                'max_total_position': 0.90,
                'min_cash_ratio': 0.10
            },
            'risk': {
                'stop_loss': 0.08,
                'take_profit': 0.30
            },
            'data': {
                'positions_file': 'data/positions.json',
                'trades_file': 'data/trades.json',
                'report_dir': 'reports/daily'
            }
        }
    
    def _load_positions(self) -> Dict:
        """加载持仓数据"""
        if self.positions_file.exists():
            try:
                with open(self.positions_file, 'r', encoding='utf-8') as f:
                    positions = json.load(f)
                    print(f"📦 已加载持仓：{len(positions)} 只股票")
                    return positions
            except Exception as e:
                print(f"⚠️ 加载持仓失败：{e}")
                return {}
        return {}
    
    def _load_trades(self) -> List[Dict]:
        """加载交易记录"""
        if self.trades_file.exists():
            try:
                with open(self.trades_file, 'r', encoding='utf-8') as f:
                    trades = json.load(f)
                    print(f"📝 已加载交易记录：{len(trades)} 条")
                    return trades
            except Exception as e:
                print(f"⚠️ 加载交易记录失败：{e}")
                return []
        return []
    
    def _save_positions(self):
        """保存持仓数据"""
        with open(self.positions_file, 'w', encoding='utf-8') as f:
            json.dump(self.positions, f, ensure_ascii=False, indent=2)
    
    def _save_trades(self):
        """保存交易记录"""
        with open(self.trades_file, 'w', encoding='utf-8') as f:
            json.dump(self.trades, f, ensure_ascii=False, indent=2)
    
    def _generate_trade_id(self) -> str:
        """生成交易 ID"""
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        return f"T{timestamp}{len(self.trades) + 1:03d}"
    
    def _calculate_commission(self, amount: float, is_sell: bool = False) -> float:
        """计算手续费"""
        commission = amount * self.config['simulation']['commission_rate']
        commission = max(commission, self.config['simulation']['min_commission'])
        
        # 卖出加收印花税
        if is_sell:
            stamp_duty = amount * self.config['simulation']['stamp_duty']
            commission += stamp_duty
        
        return round(commission, 2)
    
    def _update_positions(self):
        """更新持仓市值和盈亏（需要实时价格）"""
        from data_loader import DataLoader
        
        loader = DataLoader(source='akshare')
        
        for symbol, pos in self.positions.items():
            try:
                # 获取最新价格
                df = loader.load_price_data(symbol, days=1)
                if len(df) > 0:
                    current_price = df['close'].iloc[-1]
                    pos['current_price'] = current_price
                    pos['market_value'] = round(pos['quantity'] * current_price, 2)
                    
                    # 计算盈亏
                    cost = pos['avg_cost']
                    pos['unrealized_pnl'] = round((current_price - cost) * pos['quantity'], 2)
                    pos['pnl_percent'] = round((current_price - cost) / cost * 100, 2)
                    pos['last_update'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            except Exception as e:
                print(f"⚠️ 更新 {symbol} 价格失败：{e}")
        
        self._save_positions()
    
    def buy(self, symbol: str, quantity: int, price: float = None, reason: str = "") -> Dict:
        """
        买入股票（建仓/加仓）
        
        Args:
            symbol: 股票代码
            quantity: 数量（股）
            price: 买入价格（可选，默认使用最新价）
            reason: 买入原因
        
        Returns:
            交易结果
        """
        from data_loader import DataLoader
        
        # 获取最新价格
        if price is None:
            loader = DataLoader(source='akshare')
            df = loader.load_price_data(symbol, days=1)
            if len(df) == 0:
                return {'success': False, 'error': '无法获取股票价格'}
            price = df['close'].iloc[-1]
        
        # 计算交易金额
        amount = quantity * price
        commission = self._calculate_commission(amount, is_sell=False)
        total_cost = amount + commission
        
        # 检查资金是否充足
        if total_cost > self.cash:
            return {
                'success': False,
                'error': f'资金不足：需要 {total_cost:.2f} 元，可用 {self.cash:.2f} 元'
            }
        
        # 检查仓位限制（基于当前总资产）
        total_assets = self.cash + sum(pos.get('market_value', 0) for pos in self.positions.values())
        max_position = total_assets * self.config['position']['max_single_position']
        
        # 计算该股票当前持仓市值
        current_holding = self.positions.get(symbol, {}).get('market_value', 0)
        if amount + current_holding > max_position:
            return {
                'success': False,
                'error': f'超出单只股票仓位限制：最大 {max_position:.2f} 元 (已持有 {current_holding:.2f} 元)'
            }
        
        # 执行买入
        trade = {
            'trade_id': self._generate_trade_id(),
            'symbol': symbol,
            'action': 'BUY',
            'quantity': quantity,
            'price': price,
            'amount': amount,
            'commission': commission,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'reason': reason
        }
        
        # 更新持仓
        if symbol in self.positions:
            # 加仓：计算加权平均成本
            pos = self.positions[symbol]
            old_cost = pos['avg_cost'] * pos['quantity']
            new_cost = old_cost + amount
            pos['quantity'] += quantity
            pos['avg_cost'] = round(new_cost / pos['quantity'], 2)
            pos['build_date'] = datetime.now().strftime('%Y-%m-%d')
            print(f"➕ 加仓：{symbol} +{quantity} 股")
        else:
            # 新建仓
            self.positions[symbol] = {
                'symbol': symbol,
                'quantity': quantity,
                'avg_cost': price,
                'build_date': datetime.now().strftime('%Y-%m-%d'),
                'current_price': price,
                'market_value': amount,
                'unrealized_pnl': 0,
                'pnl_percent': 0
            }
            print(f"🏗️ 建仓：{symbol} {quantity} 股 @ {price:.2f} 元")
        
        # 扣除资金
        self.cash -= total_cost
        
        # 保存
        self.trades.append(trade)
        self._save_positions()
        self._save_trades()
        
        return {
            'success': True,
            'trade_id': trade['trade_id'],
            'symbol': symbol,
            'quantity': quantity,
            'price': price,
            'commission': commission,
            'message': f"✅ 买入成功：{symbol} {quantity} 股 @ {price:.2f} 元"
        }
    
    def sell(self, symbol: str, quantity: int = None, price: float = None, reason: str = "") -> Dict:
        """
        卖出股票（减仓/清仓）
        
        Args:
            symbol: 股票代码
            quantity: 数量（可选，默认清仓）
            price: 卖出价格
            reason: 卖出原因
        
        Returns:
            交易结果
        """
        from data_loader import DataLoader
        
        # 检查是否有持仓
        if symbol not in self.positions:
            return {'success': False, 'error': f'没有 {symbol} 的持仓'}
        
        pos = self.positions[symbol]
        
        # 默认清仓
        if quantity is None:
            quantity = pos['quantity']
        
        # 检查数量
        if quantity > pos['quantity']:
            return {
                'success': False,
                'error': f'持仓不足：持有 {pos["quantity"]} 股，尝试卖出 {quantity} 股'
            }
        
        # 获取最新价格
        if price is None:
            loader = DataLoader(source='akshare')
            df = loader.load_price_data(symbol, days=1)
            if len(df) == 0:
                return {'success': False, 'error': '无法获取股票价格'}
            price = df['close'].iloc[-1]
        
        # 计算交易金额
        amount = quantity * price
        commission = self._calculate_commission(amount, is_sell=True)
        net_proceeds = amount - commission
        
        # 执行卖出
        trade = {
            'trade_id': self._generate_trade_id(),
            'symbol': symbol,
            'action': 'SELL',
            'quantity': quantity,
            'price': price,
            'amount': amount,
            'commission': commission,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'reason': reason
        }
        
        # 更新持仓
        if quantity == pos['quantity']:
            # 清仓
            realized_pnl = (price - pos['avg_cost']) * quantity
            del self.positions[symbol]
            print(f"🗑️ 清仓：{symbol} 盈亏 {realized_pnl:.2f} 元")
        else:
            # 减仓
            pos['quantity'] -= quantity
            print(f"➖ 减仓：{symbol} -{quantity} 股")
        
        # 增加资金
        self.cash += net_proceeds
        
        # 保存
        self.trades.append(trade)
        self._save_positions()
        self._save_trades()
        
        return {
            'success': True,
            'trade_id': trade['trade_id'],
            'symbol': symbol,
            'quantity': quantity,
            'price': price,
            'commission': commission,
            'message': f"✅ 卖出成功：{symbol} {quantity} 股 @ {price:.2f} 元"
        }
    
    def check_stop_loss(self) -> List[Dict]:
        """检查止损条件，返回需要止损的股票"""
        stop_loss_rate = self.config['risk']['stop_loss']
        triggered = []
        
        for symbol, pos in self.positions.items():
            pnl_percent = pos.get('pnl_percent', 0)
            if pnl_percent <= -stop_loss_rate * 100:
                triggered.append({
                    'symbol': symbol,
                    'pnl_percent': pnl_percent,
                    'action': 'STOP_LOSS'
                })
                print(f"🚨 止损触发：{symbol} 亏损 {pnl_percent:.2f}%")
        
        return triggered
    
    def check_take_profit(self) -> List[Dict]:
        """检查止盈条件，返回需要止盈的股票"""
        take_profit_rate = self.config['risk']['take_profit']
        triggered = []
        
        for symbol, pos in self.positions.items():
            pnl_percent = pos.get('pnl_percent', 0)
            if pnl_percent >= take_profit_rate * 100:
                triggered.append({
                    'symbol': symbol,
                    'pnl_percent': pnl_percent,
                    'action': 'TAKE_PROFIT'
                })
                print(f"🎯 止盈触发：{symbol} 盈利 {pnl_percent:.2f}%")
        
        return triggered
    
    def get_status(self) -> Dict:
        """获取账户状态"""
        total_market_value = sum(pos.get('market_value', 0) for pos in self.positions.values())
        total_assets = self.cash + total_market_value
        total_pnl = total_assets - self.initial_capital
        pnl_percent = (total_pnl / self.initial_capital) * 100
        
        # 计算当日收益（需要昨日数据，简化为总收益）
        today_trades = [t for t in self.trades if t['timestamp'].startswith(datetime.now().strftime('%Y-%m-%d'))]
        
        return {
            'initial_capital': self.initial_capital,
            'cash': round(self.cash, 2),
            'market_value': round(total_market_value, 2),
            'total_assets': round(total_assets, 2),
            'total_pnl': round(total_pnl, 2),
            'pnl_percent': round(pnl_percent, 2),
            'position_count': len(self.positions),
            'trade_count': len(self.trades),
            'today_trades': len(today_trades)
        }
    
    def get_positions_list(self) -> List[Dict]:
        """获取持仓列表"""
        return list(self.positions.values())
    
    def get_trades_list(self, limit: int = 20) -> List[Dict]:
        """获取交易记录"""
        return self.trades[-limit:]


if __name__ == '__main__':
    # 测试
    pm = PositionManager()
    
    print("\n=== 账户状态 ===")
    status = pm.get_status()
    print(f"总资产：{status['total_assets']:,.2f} 元")
    print(f"可用资金：{status['cash']:,.2f} 元")
    print(f"持仓市值：{status['market_value']:,.2f} 元")
    print(f"累计盈亏：{status['total_pnl']:,.2f} 元 ({status['pnl_percent']:.2f}%)")
    print(f"持仓数量：{status['position_count']} 只")
    
    print("\n=== 持仓明细 ===")
    for pos in pm.get_positions_list():
        print(f"{pos['symbol']}: {pos['quantity']} 股 | 成本 {pos['avg_cost']:.2f} | 盈亏 {pos['pnl_percent']:.2f}%")
