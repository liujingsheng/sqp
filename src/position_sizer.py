#!/usr/bin/env python3
"""
P4: 动态仓位管理
基于 Kelly 公式 + 波动率调整的动态仓位计算
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class PositionConfig:
    """仓位配置参数"""
    max_position: float = 0.50   # 单只股票最大仓位
    min_position: float = 0.10   # 最小仓位
    kelly_fraction: float = 0.5  # Kelly 分数 (半凯利更保守)
    volatility_target: float = 0.20  # 年化波动率目标
    max_portfolio_risk: float = 0.03  # 组合单日最大亏损
    stop_loss_atr_mult: float = 2.0  # 止损 = ATR × multiplier
    take_profit_rr: float = 2.5  # 盈亏比 (止盈/止损)
    cooling_days: int = 5  # 连续亏损后冷却天数


class PositionSizer:
    """动态仓位计算器 P4"""

    def __init__(self, config: PositionConfig = None):
        self.config = config or PositionConfig()
        self._trade_history = []  # 最近交易记录
        self._consecutive_losses = 0
        self._cooling_remaining = 0

    def calculate_position(self, signal: str, confidence: float,
                           current_price: float, capital: float,
                           price_df: pd.DataFrame,
                           win_rate: float = 0.55) -> Tuple[float, float]:
        """
        计算目标仓位和止损价

        Args:
            signal: BUY/HOLD/SELL
            confidence: 预测置信度 (0-1)
            current_price: 当前价格
            capital: 可用资金
            price_df: 历史价格数据
            win_rate: 历史胜率

        Returns:
            (position_pct, stop_loss_price)
        """
        if signal != 'BUY' or self._cooling_remaining > 0:
            if self._cooling_remaining > 0:
                self._cooling_remaining -= 1
            return 0.0, 0.0

        close = price_df['close'].values
        n = len(close)

        # 1. 计算波动率
        if n >= 20:
            daily_ret = pd.Series(close).pct_change().dropna().values
            daily_vol = np.std(daily_ret[-20:])
            annual_vol = daily_vol * np.sqrt(252)
        else:
            annual_vol = self.config.volatility_target
        annual_vol = max(annual_vol, 0.05)  # 最低 5%

        # 2. 计算 ATR (用于止损)
        if n >= 14:
            high = price_df['high'].values if 'high' in price_df.columns else close
            low = price_df['low'].values if 'low' in price_df.columns else close
            tr = np.maximum.reduce([
                high[1:] - low[1:],
                np.abs(high[1:] - close[:-1]),
                np.abs(low[1:] - close[:-1])
            ])
            atr = np.mean(tr[-14:])
        else:
            atr = current_price * daily_vol

        # 3. Kelly 仓位
        avg_return = np.mean(daily_ret[-60:]) if n >= 60 else 0.001
        avg_loss = abs(np.mean(daily_ret[-60:][daily_ret[-60:] < 0])) if n >= 60 else 0.02
        avg_loss = max(avg_loss, 0.005)

        # Kelly: f* = (p*b - q) / b  where b = avg_win/avg_loss
        if avg_loss > 0:
            odds = avg_return / avg_loss if avg_return > 0 else 0.5
        else:
            odds = 0.5
        kelly_raw = (win_rate * odds - (1 - win_rate)) / max(odds, 0.1)
        kelly_raw = max(0, min(kelly_raw, 1.0))

        # 半凯利
        kelly_position = kelly_raw * self.config.kelly_fraction

        # 4. 波动率调整: 目标波动率 / 实际波动率
        vol_scalar = self.config.volatility_target / annual_vol
        vol_position = kelly_position * vol_scalar

        # 5. 置信度调整
        confidence_scalar = (confidence - 0.3) / 0.5  # conf 0.3→0, conf 0.8→1.0
        confidence_scalar = max(0, min(confidence_scalar, 1.0))

        # 6. 综合仓位
        position_pct = vol_position * (0.6 + 0.4 * confidence_scalar)
        position_pct = np.clip(position_pct,
                              self.config.min_position,
                              self.config.max_position)

        # 7. 连续亏损惩罚
        if self._consecutive_losses >= 2:
            position_pct *= 0.5  # 减半
        if self._consecutive_losses >= 4:
            position_pct = 0.0  # 暂停

        # 8. 止损价
        stop_loss = current_price - atr * self.config.stop_loss_atr_mult

        return float(position_pct), float(stop_loss)

    def record_trade(self, entry_price: float, exit_price: float, shares: int):
        """记录交易结果，用于连续亏损跟踪"""
        pnl = (exit_price - entry_price) * shares
        self._trade_history.append({
            'entry': entry_price,
            'exit': exit_price,
            'pnl': pnl,
            'win': pnl > 0
        })

        if pnl <= 0:
            self._consecutive_losses += 1
            if self._consecutive_losses >= 3:
                self._cooling_remaining = self.config.cooling_days
        else:
            self._consecutive_losses = 0
            self._cooling_remaining = 0

        # 只保留最近 20 笔
        if len(self._trade_history) > 20:
            self._trade_history = self._trade_history[-20:]

    def get_stop_loss(self, entry_price: float, price_df) -> Dict[str, float]:
        """
        获取多级止损价

        Returns:
            {'hard_stop': 硬止损价, 'trailing_stop': 移动止损价, 'atr_stop': ATR止损价}
        """
        close = price_df['close'].values

        # ATR
        if len(close) >= 14:
            high = price_df['high'].values if 'high' in price_df.columns else close
            low = price_df['low'].values if 'low' in price_df.columns else close
            tr = np.maximum.reduce([
                high[1:] - low[1:],
                np.abs(high[1:] - close[:-1]),
                np.abs(low[1:] - close[:-1])
            ])
            atr = np.mean(tr[-14:])
        else:
            atr = entry_price * 0.02

        hard_stop = entry_price * (1 - 0.08)           # -8% 硬止损
        atr_stop = entry_price - atr * self.config.stop_loss_atr_mult  # ATR 动态
        trailing_stop = entry_price * 0.95  # 从最高点回撤 5%

        return {
            'hard_stop': hard_stop,
            'atr_stop': atr_stop,
            'trailing_stop': trailing_stop,
            'stop_loss': max(hard_stop, atr_stop),  # 取较宽松的
        }

    def get_portfolio_risk(self, positions: Dict[str, Dict]) -> float:
        """
        计算组合总体风险

        Args:
            positions: {symbol: {'value': float, 'volatility': float, 'weight': float}}

        Returns:
            daily_var_95: 95% 置信度日 VaR
        """
        if not positions:
            return 0.0

        total_value = sum(p['value'] for p in positions.values())
        if total_value <= 0:
            return 0.0

        weighted_var = 0.0
        for sym, pos in positions.items():
            weight = pos['value'] / total_value
            vol = pos.get('volatility', 0.02)
            # 简化: 假设正态分布, 95% VaR = 1.65 * σ * weight
            weighted_var += 1.65 * vol * weight

        return float(weighted_var)
