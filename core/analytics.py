"""
绩效分析 - 收益率、夏普比率、最大回撤
"""

class PerformanceAnalyzer:
    """绩效分析器"""
    
    @staticmethod
    def calculate_total_return(start_value, end_value):
        """计算总收益率"""
        if start_value <= 0:
            return 0
        return ((end_value - start_value) / start_value) * 100
    
    @staticmethod
    def calculate_annualized_return(total_return, days):
        """计算年化收益率"""
        if days <= 0 or total_return <= -100:
            return 0
        years = days / 365
        if years <= 0:
            return 0
        return ((1 + total_return / 100) ** (1 / years) - 1) * 100
    
    @staticmethod
    def calculate_max_drawdown(prices):
        """计算最大回撤"""
        if not prices:
            return 0
        
        peak = prices[0]
        max_drawdown = 0
        
        for price in prices:
            if price > peak:
                peak = price
            drawdown = (peak - price) / peak * 100
            if drawdown > max_drawdown:
                max_drawdown = drawdown
        
        return max_drawdown
    
    @staticmethod
    def calculate_sharp_ratio(returns, risk_free_rate=0.02):
        """计算夏普比率"""
        if len(returns) < 2:
            return 0
        
        avg_return = sum(returns) / len(returns)
        excess_return = avg_return - (risk_free_rate / 252)  # 日化无风险利率
        
        variance = sum((r - avg_return) ** 2 for r in returns) / (len(returns) - 1)
        std_dev = variance ** 0.5
        
        if std_dev == 0:
            return 0
        
        return (excess_return / std_dev) * (252 ** 0.5)  # 年化夏普比率
    
    @staticmethod
    def calculate_win_rate(trades):
        """计算胜率"""
        if not trades:
            return 0
        
        win_count = sum(1 for t in trades if t.get('pnl', 0) > 0)
        return (win_count / len(trades)) * 100
    
    @staticmethod
    def get_summary(portfolio_history, trades):
        """获取绩效摘要"""
        if not portfolio_history:
            return {}
        
        start_value = portfolio_history[0]
        end_value = portfolio_history[-1]
        
        daily_returns = []
        for i in range(1, len(portfolio_history)):
            if portfolio_history[i-1] > 0:
                daily_return = (portfolio_history[i] - portfolio_history[i-1]) / portfolio_history[i-1]
                daily_returns.append(daily_return)
        
        total_return = PerformanceAnalyzer.calculate_total_return(start_value, end_value)
        days = len(portfolio_history)
        annualized = PerformanceAnalyzer.calculate_annualized_return(total_return, days)
        max_drawdown = PerformanceAnalyzer.calculate_max_drawdown(portfolio_history)
        sharp_ratio = PerformanceAnalyzer.calculate_sharp_ratio(daily_returns)
        win_rate = PerformanceAnalyzer.calculate_win_rate(trades)
        
        return {
            'total_return': total_return,
            'annualized_return': annualized,
            'max_drawdown': max_drawdown,
            'sharp_ratio': sharp_ratio,
            'win_rate': win_rate,
            'trade_count': len(trades),
            'days': days
        }
