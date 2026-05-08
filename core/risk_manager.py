"""
风控模块 — 资金管理、仓位控制、止损止盈、风险指标
"""
import numpy as np
from typing import Dict, Optional, List


class RiskManager:
    """风控管理器"""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        # 默认风控参数
        self.max_single_position = self.config.get('max_single_pct', 0.20)    # 单票上限 20%
        self.max_total_leverage = self.config.get('max_leverage', 1.0)        # 不加杠杆
        self.stop_loss_pct = self.config.get('stop_loss_pct', -0.08)          # -8% 止损
        self.take_profit_pct = self.config.get('take_profit_pct', 0.20)       # +20% 止盈
        self.max_drawdown_pct = self.config.get('max_drawdown_pct', -0.25)    # 最大回撤 -25%
        self.min_cash_pct = self.config.get('min_cash_pct', 0.05)             # 最少留 5% 现金
        self.risk_free_rate = 0.03                                           # 无风险利率

    def check_position_limit(self, price: float, total_assets: float) -> float:
        """返回某只股票可买入的最大金额"""
        return total_assets * self.max_single_position

    def check_stop_conditions(self, position: Dict, current_price: float,
                               total_return: float = 0) -> Dict:
        """检查止盈止损条件"""
        decisions = {}

        # 判断已有持仓
        if position and position.get('shares', 0) > 0:
            entry_price = position.get('avg_cost', current_price)
            pnl_pct = (current_price - entry_price) / entry_price

            if pnl_pct <= self.stop_loss_pct:
                decisions['action'] = 'SELL'
                decisions['reason'] = f'触及止损线 ({self.stop_loss_pct*100:.1f}%)'
                decisions['urgency'] = 'high'
                return decisions

            if pnl_pct >= self.take_profit_pct:
                decisions['action'] = 'SELL'
                decisions['reason'] = f'触及止盈线 ({self.take_profit_pct*100:.1f}%)'
                decisions['urgency'] = 'medium'
                return decisions

        # 全局回撤检查
        if total_return < self.max_drawdown_pct and position.get('shares', 0) > 0:
            decisions['action'] = 'REDUCE'
            decisions['reason'] = f'触及最大回撤限制 ({self.max_drawdown_pct*100:.1f}%)'
            decisions['urgency'] = 'high'
            return decisions

        decisions['action'] = 'HOLD'
        return decisions

    def calc_sharpe(self, returns: np.ndarray) -> float:
        """夏普比率"""
        if len(returns) < 2:
            return 0.0
        excess = returns - self.risk_free_rate / 252
        if excess.std() < 1e-10:
            return 0.0
        return np.sqrt(252) * excess.mean() / excess.std()

    def calc_sortino(self, returns: np.ndarray) -> float:
        """索提诺比率（只考虑下行波动）"""
        if len(returns) < 2:
            return 0.0
        excess = returns - self.risk_free_rate / 252
        downside = returns[returns < 0]
        if len(downside) < 2:
            return 0.0
        downside_std = downside.std()
        if downside_std < 1e-10:
            return 0.0
        return np.sqrt(252) * excess.mean() / downside_std

    def calc_max_drawdown(self, values: np.ndarray) -> Dict:
        """最大回撤及位置"""
        if len(values) < 2:
            return {'mdd': 0.0, 'mdd_start': 0, 'mdd_end': 0}
        cummax = np.maximum.accumulate(values)
        drawdown = (values - cummax) / cummax
        mdd = drawdown.min()
        mdd_end = drawdown.argmin()
        # 找到回撤开始点
        mdd_start = np.argmax(values[:mdd_end]) if mdd_end > 0 else 0
        return {'mdd': mdd, 'mdd_start': int(mdd_start), 'mdd_end': int(mdd_end)}

    def calc_var(self, returns: np.ndarray, alpha: float = 0.05) -> float:
        """在险价值 VaR（历史模拟法）"""
        if len(returns) < 10:
            return 0.0
        return np.percentile(returns, alpha * 100)

    def calc_calmar(self, annual_return: float, mdd: float) -> float:
        """Calmar 比率"""
        if abs(mdd) < 1e-10:
            return 0.0
        return annual_return / abs(mdd)

    def calc_win_rate(self, trade_returns: List[float]) -> Dict:
        """胜率、盈亏比、期望"""
        if not trade_returns:
            return {'win_rate': 0, 'profit_factor': 0, 'expectancy': 0}
        wins = [r for r in trade_returns if r > 0]
        losses = [r for r in trade_returns if r < 0]
        win_rate = len(wins) / len(trade_returns)
        avg_win = np.mean(wins) if wins else 0
        avg_loss = abs(np.mean(losses)) if losses else 0
        profit_factor = avg_win / avg_loss if avg_loss > 0 else 999.0
        expectancy = win_rate * avg_win - (1 - win_rate) * avg_loss
        return {
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'expectancy': expectancy,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'total_trades': len(trade_returns)
        }

    def check_trade(self, stock_code: str, price: float, quantity: int,
                    positions: List[Dict], total_assets: float,
                    extra: Dict = None) -> Dict:
        """综合交易检查 — 给 API /api/trade/check 使用"""
        if price <= 0:
            return {'allowed': False, 'reason': '价格无效'}
        
        proposed_value = price * quantity
        
        # 单票仓位限制
        max_single = self.max_single_position * total_assets
        if proposed_value > max_single:
            return {'allowed': False, 'reason': f'超出单票仓位限制 ({self.max_single_position*100:.0f}%)'}
        
        # 总仓位限制
        total_position_value = sum(p.get('current_value', 0) for p in positions)
        if total_position_value + proposed_value > total_assets:
            return {'allowed': False, 'reason': '超出总仓位限制'}
        
        # 现金预留
        min_cash = self.min_cash_pct * total_assets
        if total_assets - (total_position_value + proposed_value) < min_cash:
            return {'allowed': False, 'reason': f'需保留 {self.min_cash_pct*100:.0f}% 现金'}
        
        return {'allowed': True, 'reason': '通过风控检查'}

    def check_stop_loss(self, position: Dict, current_price: float) -> Dict:
        """止损检查 — 给 API /api/risk/positions 使用"""
        entry_price = position.get('avg_cost', current_price)
        if entry_price <= 0:
            return {'action': 'hold', 'reason': '无成本价'}
        pnl_pct = (current_price - entry_price) / entry_price
        if pnl_pct <= self.stop_loss_pct:
            return {'action': 'sell', 'reason': f'触及止损 ({pnl_pct*100:.1f}%)'}
        if pnl_pct >= self.take_profit_pct:
            return {'action': 'sell', 'reason': f'触及止盈 ({pnl_pct*100:.1f}%)'}
        return {'action': 'hold', 'reason': '正常'}

    def calc_bias(self, returns: np.ndarray) -> Dict:
        """偏度、峰度（用于长尾风险分析）"""
        if len(returns) < 3:
            return {'skewness': 0, 'kurtosis': 0}
        from scipy import stats
        return {
            'skewness': float(stats.skew(returns)),
            'kurtosis': float(stats.kurtosis(returns, fisher=False))
        }
