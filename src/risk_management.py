"""
动态阈值与风险管理模块 - Phase 6.3 & 6.4
根据市场状态动态调整开仓阈值，实现止盈止损和仓位管理
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple


class DynamicThreshold:
    """动态阈值管理器"""
    
    def __init__(self):
        self.base_threshold = 0.55  # 基础开仓阈值
        self.min_threshold = 0.50
        self.max_threshold = 0.75
        
    def get_market_state(self, data: pd.DataFrame) -> Dict:
        """
        识别市场状态
        
        Returns:
            市场状态字典：trend(趋势/震荡), volatility(波动率), confidence(置信度)
        """
        close = data['close']
        
        # 1. 趋势识别 (ADX 简化版)
        ma20 = close.rolling(20).mean()
        ma50 = close.rolling(50).mean()
        
        # MA 多头排列：趋势向上
        trend_up = ma20.iloc[-1] > ma50.iloc[-1] and ma20.iloc[-1] > ma20.iloc[-5]
        # MA 空头排列：趋势向下
        trend_down = ma20.iloc[-1] < ma50.iloc[-1] and ma20.iloc[-1] < ma20.iloc[-5]
        
        if trend_up or trend_down:
            market_state = 'trending'
            trend_strength = abs(ma20.iloc[-1] - ma50.iloc[-1]) / ma50.iloc[-1]
        else:
            market_state = 'ranging'
            trend_strength = 0
        
        # 2. 波动率识别
        volatility = close.pct_change().rolling(20).std().iloc[-1]
        historical_vol = close.pct_change().rolling(60).std().mean()
        
        if volatility > historical_vol * 1.5:
            vol_state = 'high'
        elif volatility < historical_vol * 0.7:
            vol_state = 'low'
        else:
            vol_state = 'normal'
        
        # 3. 置信度评估
        confidence = 0.5
        if market_state == 'trending' and trend_strength > 0.02:
            confidence += 0.15  # 趋势明显，置信度高
        if vol_state == 'normal':
            confidence += 0.10  # 波动率正常，预测更可靠
        if len(data) > 200:
            confidence += 0.05  # 数据充足
        
        return {
            'state': market_state,
            'trend_direction': 'up' if trend_up else ('down' if trend_down else 'neutral'),
            'trend_strength': trend_strength,
            'volatility': volatility,
            'vol_state': vol_state,
            'confidence': min(confidence, 0.95)
        }
    
    def get_threshold(self, market_state: Dict, prediction_confidence: float) -> float:
        """
        根据市场状态和预测置信度动态调整开仓阈值
        
        Args:
            market_state: 市场状态字典
            prediction_confidence: 模型预测置信度
            
        Returns:
            动态开仓阈值
        """
        threshold = self.base_threshold
        
        # 1. 趋势市降低阈值（顺势交易）
        if market_state['state'] == 'trending':
            threshold -= 0.05
            print(f"   趋势市：阈值 -5% → {threshold:.2f}")
        
        # 2. 震荡市提高阈值（谨慎交易）
        elif market_state['state'] == 'ranging':
            threshold += 0.08
            print(f"   震荡市：阈值 +8% → {threshold:.2f}")
        
        # 3. 高波动率提高阈值（风险大）
        if market_state['vol_state'] == 'high':
            threshold += 0.07
            print(f"   高波动：阈值 +7% → {threshold:.2f}")
        
        # 4. 低置信度提高阈值
        if prediction_confidence < 0.55:
            threshold += 0.10
            print(f"   低置信度：阈值 +10% → {threshold:.2f}")
        elif prediction_confidence > 0.70:
            threshold -= 0.05
            print(f"   高置信度：阈值 -5% → {threshold:.2f}")
        
        # 限制在合理范围
        threshold = max(self.min_threshold, min(self.max_threshold, threshold))
        
        return threshold


class RiskManager:
    """风险管理器"""
    
    def __init__(self, initial_capital: float = 100000):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.positions = {}  # 持仓记录
        
        # 风险参数
        self.max_position_ratio = 0.30  # 单只股票最大仓位 30%
        self.stop_loss_pct = 0.03  # 止损 3%
        self.take_profit_pct = 0.05  # 止盈 5%
        self.max_drawdown = 0.10  # 最大回撤 10%
        
    def calculate_position_size(self, price: float, confidence: float, 
                                market_state: Dict) -> Tuple[int, float]:
        """
        计算开仓仓位（凯利公式简化版）
        
        Returns:
            (股数，仓位比例)
        """
        # 凯利公式：f = (p * b - q) / b
        # p = 胜率，q = 败率，b = 盈亏比
        
        win_rate = confidence  # 用置信度估计胜率
        lose_rate = 1 - win_rate
        profit_loss_ratio = self.take_profit_pct / self.stop_loss_pct  # 5%/3% = 1.67
        
        # 凯利仓位
        kelly_fraction = (win_rate * profit_loss_ratio - lose_rate) / profit_loss_ratio
        kelly_fraction = max(0, min(kelly_fraction, self.max_position_ratio))  # 限制在 0-30%
        
        # 根据市场状态调整
        if market_state['vol_state'] == 'high':
            kelly_fraction *= 0.7  # 高波动降仓
        elif market_state['vol_state'] == 'low':
            kelly_fraction *= 1.2  # 低波动加仓
        
        # 计算股数
        position_value = self.current_capital * kelly_fraction
        shares = int(position_value / price / 100) * 100  # 整百股
        
        return shares, kelly_fraction
    
    def check_stop_loss_take_profit(self, symbol: str, current_price: float) -> Optional[str]:
        """
        检查是否需要止盈止损
        
        Returns:
            操作信号：'buy', 'sell', 'hold'
        """
        if symbol not in self.positions:
            return 'hold'
        
        position = self.positions[symbol]
        cost_price = position['cost_price']
        shares = position['shares']
        
        # 计算盈亏
        profit_pct = (current_price - cost_price) / cost_price
        
        # 止损检查
        if profit_pct <= -self.stop_loss_pct:
            print(f"   ⚠️  触发止损：{profit_pct:.1%} (阈值：-{self.stop_loss_pct:.1%})")
            return 'sell'
        
        # 止盈检查
        if profit_pct >= self.take_profit_pct:
            print(f"   ✅ 触发止盈：{profit_pct:.1%} (阈值：+{self.take_profit_pct:.1%})")
            return 'sell'
        
        return 'hold'
    
    def execute_trade(self, symbol: str, action: str, price: float, shares: int):
        """执行交易"""
        if action == 'buy':
            cost = price * shares
            if cost > self.current_capital:
                shares = int(self.current_capital / price / 100) * 100
                cost = price * shares
            
            self.current_capital -= cost
            
            # 更新持仓
            if symbol in self.positions:
                old = self.positions[symbol]
                avg_price = (old['cost_price'] * old['shares'] + cost) / (old['shares'] + shares)
                self.positions[symbol] = {
                    'cost_price': avg_price,
                    'shares': old['shares'] + shares
                }
            else:
                self.positions[symbol] = {
                    'cost_price': price,
                    'shares': shares
                }
            
            print(f"   买入 {symbol}: {shares}股 @ {price:.2f}, 花费 {cost:.2f}")
            
        elif action == 'sell':
            if symbol not in self.positions:
                return
            
            shares = min(shares, self.positions[symbol]['shares'])
            if shares <= 0:
                return
            
            revenue = price * shares
            self.current_capital += revenue
            
            # 更新持仓
            self.positions[symbol]['shares'] -= shares
            if self.positions[symbol]['shares'] <= 0:
                del self.positions[symbol]
            
            print(f"   卖出 {symbol}: {shares}股 @ {price:.2f}, 收入 {revenue:.2f}")
    
    def get_portfolio_summary(self) -> Dict:
        """获取投资组合摘要"""
        total_value = self.current_capital
        
        for symbol, position in self.positions.items():
            total_value += position['shares'] * position['cost_price']  # 简化：用成本价
        
        total_return = (total_value - self.initial_capital) / self.initial_capital
        max_drawdown = 0  # 简化
        
        return {
            'initial_capital': self.initial_capital,
            'current_capital': self.current_capital,
            'total_value': total_value,
            'total_return': total_return,
            'max_drawdown': max_drawdown,
            'positions': len(self.positions),
            'cash_ratio': self.current_capital / total_value
        }


def test_risk_management():
    """测试风险管理模块"""
    print('=== 测试动态阈值与风险管理 ===\n')
    
    # 创建测试数据
    dates = pd.date_range('2025-01-01', periods=200, freq='D')
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.02, 200)
    close = 100 * np.cumprod(1 + returns)
    
    data = pd.DataFrame({
        'date': dates,
        'close': close,
        'high': close * (1 + np.abs(np.random.normal(0, 0.01, 200))),
        'low': close * (1 - np.abs(np.random.normal(0, 0.01, 200))),
        'volume': np.random.randint(1000000, 5000000, 200)
    })
    
    # 1. 测试市场状态识别
    print('1. 市场状态识别:')
    dt = DynamicThreshold()
    state = dt.get_market_state(data)
    print(f"   市场状态：{state['state']}")
    print(f"   趋势方向：{state['trend_direction']}")
    print(f"   波动率：{state['vol_state']}")
    print(f"   置信度：{state['confidence']:.1%}")
    print()
    
    # 2. 测试动态阈值
    print('2. 动态阈值计算:')
    threshold = dt.get_threshold(state, prediction_confidence=0.65)
    print(f"   最终阈值：{threshold:.2f}")
    print()
    
    # 3. 测试仓位管理
    print('3. 仓位管理 (凯利公式):')
    rm = RiskManager(initial_capital=100000)
    shares, position_ratio = rm.calculate_position_size(
        price=100, 
        confidence=0.65, 
        market_state=state
    )
    print(f"   建议仓位：{shares}股")
    print(f"   仓位比例：{position_ratio:.1%}")
    print()
    
    # 4. 模拟交易
    print('4. 模拟交易测试:')
    rm.execute_trade('600519_SH', 'buy', price=1450, shares=100)
    print()
    
    # 5. 投资组合摘要
    print('5. 投资组合摘要:')
    summary = rm.get_portfolio_summary()
    print(f"   初始资金：¥{summary['initial_capital']:,.0f}")
    print(f"   当前现金：¥{summary['current_capital']:,.0f}")
    print(f"   持仓数量：{summary['positions']}")
    print(f"   现金比例：{summary['cash_ratio']:.1%}")
    print()
    
    print('=== 测试完成 ===')
    
    return state, threshold, rm


if __name__ == '__main__':
    test_risk_management()
