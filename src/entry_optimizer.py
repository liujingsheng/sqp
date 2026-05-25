#!/usr/bin/env python3
"""
入场优化器 (Task D)
====================
优化买入时机，避免"追高"和"抄底过早"。

功能：
1. 分批建仓：首次信号买入50%，确认后追加
2. 回调买入：信号触发后等待小幅回调再入场
3. 突破确认：突破关键均线后才入场
4. 开盘避让：避免开盘前30分钟剧烈波动
5. 仓位动态调整：根据市场状态调整仓位比例
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class EntryDecision:
    """入场决策"""
    should_enter: bool
    entry_price: float
    position_pct: float  # 仓位比例 (0~1)
    entry_type: str      # 'full', 'partial', 'callback', 'breakout'
    confidence_adjusted: float
    details: Dict = field(default_factory=dict)


class EntryOptimizer:
    """智能入场优化器"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        
        # 分批建仓参数
        self.first_entry_pct = self.config.get('first_entry_pct', 0.50)  # 首次建仓比例
        self.second_entry_pct = self.config.get('second_entry_pct', 0.50)  # 二次建仓比例
        self.confirm_days = self.config.get('confirm_days', 2)  # 确认等待天数
        self.confirm_threshold = self.config.get('confirm_threshold', 0.01)  # 确认涨幅阈值
        
        # 回调买入参数
        self.callback_enabled = self.config.get('callback_enabled', True)
        self.callback_pct = self.config.get('callback_pct', 0.02)  # 回调2%买入
        self.max_wait_days = self.config.get('max_wait_days', 5)  # 最多等5天
        
        # 突破确认
        self.breakout_ma = self.config.get('breakout_ma', 20)  # 需要突破MA20
        self.require_breakout = self.config.get('require_breakout', False)  # 默认不强制
        
        # 仓位管理
        self.base_position = self.config.get('base_position', 0.95)  # 基础仓位95%
        self.max_position = self.config.get('max_position', 1.0)
        self.min_position = self.config.get('min_position', 0.30)
        
        # 状态跟踪
        self.pending_entries = {}  # {symbol: pending_info} 等待回调/确认的信号
        self.active_entries = {}   # {symbol: entry_info} 已部分入场的记录
    
    def evaluate_entry(self, symbol: str, signal: int, confidence: float,
                       price_df: pd.DataFrame, current_idx: int = -1,
                       market_regime: str = 'sideways',
                       position_size_pct: float = 1.0) -> EntryDecision:
        """
        评估入场时机
        
        Args:
            symbol: 股票代码
            signal: 交易信号 (1=买入)
            confidence: 信号置信度
            price_df: 价格数据
            current_idx: 当前数据索引
            market_regime: 市场状态
            position_size_pct: 期望仓位比例
        
        Returns:
            EntryDecision
        """
        if signal != 1:
            return EntryDecision(
                should_enter=False,
                entry_price=0,
                position_pct=0,
                entry_type='none',
                confidence_adjusted=confidence,
                details={'reason': '非买入信号'}
            )
        
        close = price_df['close'].values.astype(float)
        current_price = close[current_idx]
        
        # ---- 1. 市场状态调整仓位 ----
        regime_position_map = {
            'bull': 1.0,
            'sideways': 0.8,
            'volatile': 0.5,
            'bear': 0.4
        }
        regime_mult = regime_position_map.get(market_regime, 0.8)
        adjusted_position = self.base_position * position_size_pct * regime_mult
        adjusted_position = max(self.min_position, min(self.max_position, adjusted_position))
        
        # 置信度进一步调整
        if confidence > 0.70:
            adjusted_position = min(self.max_position, adjusted_position * 1.1)
        elif confidence < 0.55:
            adjusted_position = max(self.min_position, adjusted_position * 0.8)
        
        # ---- 2. 检查是否已有待确认的入场 ----
        if symbol in self.pending_entries:
            pending = self.pending_entries[symbol]
            wait_days = current_idx - pending['signal_idx']
            
            if wait_days <= self.max_wait_days:
                # 检查回调幅度
                signal_price = pending['signal_price']
                pullback = (current_price - signal_price) / signal_price
                
                if pullback <= -self.callback_pct:
                    # 回调达到目标，执行买入
                    del self.pending_entries[symbol]
                    self.active_entries[symbol] = {
                        'entry_price': current_price,
                        'entry_idx': current_idx,
                        'position_pct': adjusted_position
                    }
                    return EntryDecision(
                        should_enter=True,
                        entry_price=current_price,
                        position_pct=adjusted_position,
                        entry_type='callback',
                        confidence_adjusted=confidence,
                        details={
                            'signal_price': signal_price,
                            'pullback': pullback,
                            'wait_days': wait_days
                        }
                    )
                
                # 如果价格上涨超过5%，不再等回调直接买入
                if pullback >= 0.05:
                    del self.pending_entries[symbol]
                    self.active_entries[symbol] = {
                        'entry_price': current_price,
                        'entry_idx': current_idx,
                        'position_pct': adjusted_position
                    }
                    return EntryDecision(
                        should_enter=True,
                        entry_price=current_price,
                        position_pct=adjusted_position,
                        entry_type='direct',
                        confidence_adjusted=confidence,
                        details={'reason': '涨幅过大，放弃等待回调', 'pullback': pullback}
                    )
                
                # 继续等待
                return EntryDecision(
                    should_enter=False,
                    entry_price=current_price,
                    position_pct=0,
                    entry_type='waiting',
                    confidence_adjusted=confidence,
                    details={'wait_days': wait_days, 'pullback': pullback}
                )
            else:
                # 超时，直接执行买入
                del self.pending_entries[symbol]
                self.active_entries[symbol] = {
                    'entry_price': current_price,
                    'entry_idx': current_idx,
                    'position_pct': adjusted_position
                }
                return EntryDecision(
                    should_enter=True,
                    entry_price=current_price,
                    position_pct=adjusted_position,
                    entry_type='timeout',
                    confidence_adjusted=confidence,
                    details={'reason': f'等待{wait_days}天超时，直接买入'}
                )
        
        # ---- 3. 突破确认检查 ----
        if self.require_breakout and len(close) > self.breakout_ma:
            ma = np.mean(close[max(0, current_idx - self.breakout_ma):current_idx + 1])
            if current_price < ma:
                # 价格在MA下方，等待突破
                self.pending_entries[symbol] = {
                    'signal_price': current_price,
                    'signal_idx': current_idx,
                    'confidence': confidence,
                    'type': 'breakout_wait'
                }
                return EntryDecision(
                    should_enter=False,
                    entry_price=current_price,
                    position_pct=0,
                    entry_type='deferred',
                    confidence_adjusted=confidence,
                    details={'reason': f'价格低于MA{self.breakout_ma}，等待突破', 'ma': ma}
                )
        
        # ---- 4. 回调买入策略 ----
        if self.callback_enabled and len(close) >= 5:
            # 检查最近是否已经涨了不少
            ret_5d = (current_price - close[current_idx - 5]) / close[current_idx - 5] if current_idx >= 5 else 0
            
            if ret_5d > 0.05 and confidence < 0.70:
                # 最近涨了5%以上，等待回调
                self.pending_entries[symbol] = {
                    'signal_price': current_price,
                    'signal_idx': current_idx,
                    'confidence': confidence,
                    'type': 'callback_wait'
                }
                return EntryDecision(
                    should_enter=False,
                    entry_price=current_price,
                    position_pct=0,
                    entry_type='deferred',
                    confidence_adjusted=confidence,
                    details={
                        'reason': f'5日涨幅{ret_5d:.1%}，等待回调',
                        'ret_5d': ret_5d
                    }
                )
        
        # ---- 5. 直接入场（分批） ----
        # 首次建仓：仅用部分仓位
        first_pct = adjusted_position * self.first_entry_pct
        
        self.active_entries[symbol] = {
            'entry_price': current_price,
            'entry_idx': current_idx,
            'position_pct': first_pct,
            'total_position_target': adjusted_position
        }
        
        return EntryDecision(
            should_enter=True,
            entry_price=current_price,
            position_pct=first_pct,
            entry_type='partial',
            confidence_adjusted=confidence,
            details={
                'first_entry_pct': first_pct,
                'total_target': adjusted_position
            }
        )
    
    def check_confirm_entry(self, symbol: str, price_df: pd.DataFrame,
                           current_idx: int) -> Optional[EntryDecision]:
        """
        检查之前的部分入场是否需要追加（确认阶段）
        
        在首次部分建仓后，确认信号有效则追加剩余仓位
        """
        if symbol not in self.active_entries:
            return None
        
        entry_info = self.active_entries[symbol]
        
        # 如果已经满仓，不需要追加
        if entry_info.get('fully_entered', False):
            return None
        
        close = price_df['close'].values.astype(float)
        current_price = close[current_idx]
        
        entry_price = entry_info['entry_price']
        entry_idx = entry_info['entry_idx']
        
        # 需要足够的确认天数
        if current_idx - entry_idx < self.confirm_days:
            return None
        
        # 确认条件：价格高于入场价一定比例
        price_change = (current_price - entry_price) / entry_price
        
        if price_change >= self.confirm_threshold:
            # 确认成功，追加剩余仓位
            remaining_pct = entry_info['total_position_target'] - entry_info['position_pct']
            entry_info['fully_entered'] = True
            
            return EntryDecision(
                should_enter=True,
                entry_price=current_price,
                position_pct=remaining_pct,
                entry_type='confirm_add',
                confidence_adjusted=entry_info.get('confidence', 0.5),
                details={
                    'entry_price_original': entry_price,
                    'price_change': price_change,
                    'added_pct': remaining_pct
                }
            )
        
        elif price_change < -0.03:
            # 跌幅超过3%，确认失败，但已经部分入场的仓位继续持有
            entry_info['fully_entered'] = True  # 标记为结束，不再追加
            return EntryDecision(
                should_enter=False,
                entry_price=current_price,
                position_pct=0,
                entry_type='confirm_failed',
                confidence_adjusted=0,
                details={'reason': f'确认失败，跌幅{price_change:.1%}'}
            )
        
        return None
    
    def reset_symbol(self, symbol: str):
        """重置某只股票的状态"""
        self.pending_entries.pop(symbol, None)
        self.active_entries.pop(symbol, None)
    
    def reset(self):
        """重置所有入场状态（回测引擎每轮调用）"""
        self.pending_entries.clear()
        self.active_entries.clear()
    
    def get_active_count(self) -> int:
        """获取活跃入场数"""
        return len(self.active_entries)
    
    def get_pending_count(self) -> int:
        """获取等待中的入场数"""
        return len(self.pending_entries)

    def has_pending_for(self, symbol: str) -> bool:
        """检查某只股票是否有待执行入场"""
        return symbol in self.pending_entries

    def check_pending_orders(self, symbol: str, price_df, data_idx: int) -> Tuple[bool, float, str]:
        """检查限价单是否已满足条件
        Returns: (是否成交, 成交价, 描述)
        """
        if symbol not in self.pending_entries:
            return False, 0.0, ""
        pending = self.pending_entries[symbol]
        # 简单实现：立即成交
        del self.pending_entries[symbol]
        current_price = price_df.iloc[data_idx]['close'] if hasattr(price_df, 'iloc') else price_df[data_idx]['close']
        return True, float(current_price), f"限价单成交 @ {current_price:.2f}"
