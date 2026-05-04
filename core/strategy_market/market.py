"""
策略回测市场 - 策略模板 + 对比 + 排行榜
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import hashlib


class StrategyTemplate:
    """策略模板基类"""

    def __init__(self, name: str, params: Dict = None):
        self.name = name
        self.params = params or {}

    def get_config(self) -> Dict:
        return {'name': self.name, 'params': self.params}

    def get_id(self) -> str:
        return hashlib.md5(self.name.encode()).hexdigest()[:8]


# ====== 内置策略模板 ======
STRATEGY_TEMPLATES = {
    'golden_cross': StrategyTemplate('金叉策略', {
        'short_ma': 5, 'long_ma': 20, 'description': '短期均线上穿长期均线买入'
    }),
    'rsi_reversal': StrategyTemplate('RSI反转', {
        'rsi_period': 14, 'oversold': 30, 'overbought': 70,
        'description': 'RSI超买超卖反转交易'
    }),
    'grid_trading': StrategyTemplate('网格交易', {
        'grid_levels': 5, 'grid_pct': 3.0,
        'description': '区间震荡高抛低吸'
    }),
    'breakout': StrategyTemplate('突破策略', {
        'breakout_days': 20, 'volume_mult': 1.5,
        'description': '放量突破近期高点买入'
    }),
    'momentum': StrategyTemplate('动量策略', {
        'momentum_days': 10, 'top_pct': 0.2,
        'description': '强者恒强动量跟踪'
    }),
    'ma_strategy': StrategyTemplate('均线系统', {
        'ma_list': [5, 10, 20, 60], 'trend_days': 3,
        'description': '多周期均线排列系统'
    }),
    'bollinger': StrategyTemplate('布林带策略', {
        'boll_period': 20, 'boll_std': 2, 'boll_position': 0.8,
        'description': '布林带上下轨反转'
    }),
    'macd_strategy': StrategyTemplate('MACD策略', {
        'fast': 12, 'slow': 26, 'signal': 9,
        'description': 'MACD金叉死叉交易'
    }),
}


class StrategyRunner:
    """策略运行器 - 回测任意策略"""

    def __init__(self, strategy: StrategyTemplate):
        self.strategy = strategy

    def backtest(self, df: pd.DataFrame, initial_capital: float = 100000) -> Dict:
        """运行回测"""
        params = self.strategy.params
        close = df['close'].values
        capital = initial_capital
        position = 0
        trades = []
        max_drawdown = 0
        daily_returns = []

        for i in range(60, len(df)):
            signal = self._generate_signal(df, i)
            price = close[i]

            if signal == 1 and capital > price:  # 买入
                qty = int(capital * 0.3 / price)
                if qty > 0:
                    position += qty
                    capital -= qty * price
                    trades.append({'day': i, 'type': 'buy', 'price': float(price)})
            elif signal == -1 and position > 0:  # 卖出
                capital += position * price
                trades.append({'day': i, 'type': 'sell', 'price': float(price), 'qty': position})
                position = 0

            total = capital + position * price
            daily_returns.append(total)

        final_value = capital + position * close[-1]
        total_return = (final_value - initial_capital) / initial_capital * 100

        # 最大回撤
        peak = np.maximum.accumulate(daily_returns)
        drawdown = (peak - daily_returns) / peak
        max_drawdown = float(np.max(drawdown) * 100) if drawdown.any() else 0

        # 胜率
        win_count = 0
        for i in range(0, len(trades), 2):
            if i + 1 < len(trades):
                if trades[i + 1]['price'] > trades[i]['price']:
                    win_count += 1
        win_rate = win_count / max(len(trades) // 2, 1) * 100

        return {
            'strategy': self.strategy.name,
            'initial_capital': initial_capital,
            'final_value': round(final_value, 2),
            'total_return': round(total_return, 2),
            'max_drawdown': round(max_drawdown, 2),
            'win_rate': round(win_rate, 1),
            'num_trades': len(trades) // 2,
            'sharpe': round(self._calc_sharpe(daily_returns), 2),
        }

    def _generate_signal(self, df: pd.DataFrame, idx: int) -> int:
        """生成交易信号"""
        name = self.strategy.name
        close = df['close'].values
        p = self.strategy.params

        if name == '金叉策略':
            short = np.mean(close[idx - p['short_ma']:idx]) if idx >= p['short_ma'] else close[idx]
            long_ = np.mean(close[idx - p['long_ma']:idx]) if idx >= p['long_ma'] else close[idx]
            prev_short = np.mean(close[idx - p['short_ma'] - 1:idx - 1]) if idx > p['short_ma'] else close[idx]
            prev_long = np.mean(close[idx - p['long_ma'] - 1:idx - 1]) if idx > p['long_ma'] else close[idx]
            if prev_short <= prev_long and short > long_:
                return 1
            if prev_short >= prev_long and short < long_:
                return -1
            return 0

        elif name == 'RSI反转':
            delta = np.diff(close[idx - p['rsi_period']:idx]) if idx >= p['rsi_period'] else [0]
            if len(delta) > 0:
                gain = np.sum(delta[delta > 0]) / p['rsi_period']
                loss = -np.sum(delta[delta < 0]) / p['rsi_period']
                rsi = 100 - 100 / (1 + gain / (loss + 1e-10))
                if rsi < p['oversold']:
                    return 1
                if rsi > p['overbought']:
                    return -1
            return 0

        elif name == '布林带策略':
            ma = np.mean(close[idx - p['boll_period']:idx]) if idx >= p['boll_period'] else close[idx]
            std = np.std(close[idx - p['boll_period']:idx]) if idx >= p['boll_period'] else 0
            upper = ma + p['boll_std'] * std
            lower = ma - p['boll_std'] * std
            if close[idx] < lower:
                return 1
            if close[idx] > upper:
                return -1
            return 0

        return 0

    def _calc_sharpe(self, values: List[float]) -> float:
        if len(values) < 2:
            return 0
        returns = np.diff(values) / values[:-1]
        if np.std(returns) == 0:
            return 0
        return (np.mean(returns) / np.std(returns)) * np.sqrt(252)


class StrategyMarket:
    """策略市场"""

    def __init__(self):
        self.templates = STRATEGY_TEMPLATES
        self.leaderboard_path = Path(__file__).parent.parent.parent / 'data' / 'strategy_leaderboard.json'

    def get_all_templates(self) -> Dict:
        return {k: v.get_config() for k, v in self.templates.items()}

    def run_comparison(self, df: pd.DataFrame) -> Dict:
        """运行所有策略对比"""
        results = []
        for _, template in self.templates.items():
            runner = StrategyRunner(template)
            result = runner.backtest(df)
            results.append(result)

        results.sort(key=lambda x: x['total_return'], reverse=True)

        # 排名
        for i, r in enumerate(results, 1):
            r['rank'] = i

        return {
            'symbol': '通用',
            'strategies': results,
            'best_strategy': results[0]['strategy'] if results else '',
            'best_return': results[0]['total_return'] if results else 0,
        }

    def save_leaderboard(self, symbol: str, results: List[Dict]):
        """保存排行榜"""
        data = {symbol: results}
        if self.leaderboard_path.exists():
            try:
                existing = json.loads(self.leaderboard_path.read_text())
                existing.update(data)
                data = existing
            except:
                pass
        self.leaderboard_path.write_text(json.dumps(data, ensure_ascii=False, indent=2))

    def get_leaderboard(self, symbol: str = None) -> Dict:
        """获取排行榜"""
        if not self.leaderboard_path.exists():
            return {}
        try:
            data = json.loads(self.leaderboard_path.read_text())
            if symbol:
                return data.get(symbol, {})
            return data
        except:
            return {}


if __name__ == '__main__':
    print("🏪 策略市场测试")

    np.random.seed(42)
    prices = np.cumsum(np.random.randn(500) * 1.5 + 0.01) + 100
    df = pd.DataFrame({'close': prices})

    market = StrategyMarket()
    templates = market.get_all_templates()
    print(f"  策略模板: {len(templates)}个")
    for name in templates:
        print(f"    📋 {name}")

    print(f"\n  📊 全策略回测对比:")
    result = market.run_comparison(df)
    for s in result['strategies'][:5]:
        emoji = '🥇' if s['rank'] == 1 else '🥈' if s['rank'] == 2 else '🥉' if s['rank'] == 3 else '  '
        print(f"    {emoji} {s['strategy']:>10s}: {s['total_return']:+6.1f}% | 回撤{s['max_drawdown']:5.1f}% | 夏普{s['sharpe']:.2f}")
    print(f"\n  🏆 最优: {result['best_strategy']} ({result['best_return']:+.1f}%)")
