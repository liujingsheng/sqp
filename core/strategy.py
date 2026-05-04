"""
策略引擎 - 多策略框架
支持：趋势策略、均值回归、网格策略
"""

class Strategy:
    """策略基类"""
    def __init__(self, name):
        self.name = name
        self.signals = []
        self.performance = {
            'total_return': 0,
            'win_rate': 0,
            'sharp_ratio': 0,
            'max_drawdown': 0,
            'trade_count': 0
        }
    
    def generate_signal(self, data):
        """生成交易信号 - 子类实现"""
        raise NotImplementedError
    
    def calculate_performance(self, trades):
        """计算绩效指标"""
        if not trades:
            return self.performance
        
        total_return = sum(t['return'] for t in trades)
        win_count = sum(1 for t in trades if t['return'] > 0)
        
        self.performance['total_return'] = total_return
        self.performance['win_rate'] = (win_count / len(trades)) * 100 if trades else 0
        self.performance['trade_count'] = len(trades)
        
        # 夏普比率（简化计算）
        if len(trades) > 1:
            returns = [t['return'] for t in trades]
            avg_return = sum(returns) / len(returns)
            std_return = (sum((r - avg_return) ** 2 for r in returns) / len(returns)) ** 0.5
            self.performance['sharp_ratio'] = avg_return / std_return if std_return > 0 else 0
        
        return self.performance

class TrendStrategy(Strategy):
    """趋势跟踪策略"""
    def __init__(self, short_window=5, long_window=20):
        super().__init__('趋势跟踪')
        self.short_window = short_window
        self.long_window = long_window
    
    def generate_signal(self, predictions):
        """基于预测趋势生成信号"""
        if len(predictions) < 2:
            return 'HOLD'
        
        prices = [p.get('price', 0) for p in predictions]
        if len(prices) < 2:
            return 'HOLD'
        
        short_trend = prices[-1] - prices[0]
        
        if short_trend > prices[0] * 0.02:  # 上涨 > 2%
            return 'BUY'
        elif short_trend < -prices[0] * 0.02:  # 下跌 > 2%
            return 'SELL'
        else:
            return 'HOLD'

class MeanReversionStrategy(Strategy):
    """均值回归策略"""
    def __init__(self, threshold=0.03):
        super().__init__('均值回归')
        self.threshold = threshold
    
    def generate_signal(self, predictions):
        """基于均值回归生成信号"""
        if len(predictions) < 3:
            return 'HOLD'
        
        prices = [p.get('price', 0) for p in predictions]
        avg_price = sum(prices) / len(prices)
        current_price = prices[-1]
        
        deviation = (current_price - avg_price) / avg_price
        
        if deviation < -self.threshold:  # 低于均值 3%
            return 'BUY'
        elif deviation > self.threshold:  # 高于均值 3%
            return 'SELL'
        else:
            return 'HOLD'

# 策略注册表
STRATEGIES = {
    'trend': TrendStrategy,
    'mean_reversion': MeanReversionStrategy,
}

def get_strategy(name='trend'):
    """获取策略实例"""
    strategy_class = STRATEGIES.get(name)
    if strategy_class:
        return strategy_class()
    return TrendStrategy()

def backtest_strategy(strategy, predictions_list):
    """回测策略"""
    results = []
    for pred_data in predictions_list:
        signal = strategy.generate_signal(pred_data.get('predictions_5d', []))
        results.append({
            'symbol': pred_data.get('symbol'),
            'signal': signal,
            'predictions': pred_data.get('predictions_5d', [])
        })
    return results
