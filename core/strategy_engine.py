"""
多策略引擎 - 支持趋势/反转/网格/定投策略并行
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime


class StrategyEngine:
    """多策略引擎"""

    STRATEGIES = {
        'trend': '趋势跟踪 - 均线多头排列',
        'reversal': '均值回归 - 超买超卖反转',
        'grid': '网格交易 - 区间震荡高抛低吸',
        'dca': '定投策略 - 定期定额',
        'momentum': '动量策略 - 强者恒强',
    }

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.active_strategies = []

    def analyze(self, df: pd.DataFrame, strategy: str = 'trend') -> Dict:
        """运行指定策略分析"""
        if strategy == 'trend':
            return self._trend_strategy(df)
        elif strategy == 'reversal':
            return self._reversal_strategy(df)
        elif strategy == 'grid':
            return self._grid_strategy(df)
        elif strategy == 'momentum':
            return self._momentum_strategy(df)
        return {'signal': 'HOLD', 'confidence': 0}

    def _trend_strategy(self, df: pd.DataFrame) -> Dict:
        """趋势跟踪 - 均线+MACD"""
        close = df['close'].values
        if len(close) < 60:
            return {'signal': 'HOLD', 'confidence': 0.5}

        ma5 = np.mean(close[-5:])
        ma10 = np.mean(close[-10:])
        ma20 = np.mean(close[-20:])
        ma60 = np.mean(close[-60:])

        # 多头排列得分
        trend_score = 0
        if ma5 > ma10 > ma20 > ma60:
            trend_score += 0.6  # 完美多头
        elif ma5 > ma10 and ma10 > ma20:
            trend_score += 0.3
        elif ma5 < ma10 < ma20 < ma60:
            trend_score -= 0.5  # 空头排列

        # 均线角度
        ma20_slope = (ma20 - np.mean(close[-40:-20])) / np.mean(close[-40:-20])
        trend_score += np.clip(ma20_slope * 5, -0.3, 0.3)

        signal = 'BUY' if trend_score > 0.3 else 'SELL' if trend_score < -0.2 else 'HOLD'
        return {'signal': signal, 'confidence': abs(trend_score) + 0.3, 'score': round(trend_score, 3)}

    def _reversal_strategy(self, df: pd.DataFrame) -> Dict:
        """均值回归 - RSI超买超卖反转"""
        close = df['close'].values
        if len(close) < 20:
            return {'signal': 'HOLD', 'confidence': 0.5}

        # RSI
        delta = np.diff(close[-20:])
        gain = np.sum(delta[delta > 0]) / 20
        loss = -np.sum(delta[delta < 0]) / 20
        rs = gain / (loss + 1e-10)
        rsi = 100 - 100 / (1 + rs)

        # 布林带位置
        ma20 = np.mean(close[-20:])
        std20 = np.std(close[-20:])
        boll_pos = (close[-1] - ma20) / (std20 + 1e-10)

        score = 0
        if rsi < 30:  # 超卖 → 看涨
            score += 0.5
        elif rsi > 70:  # 超买 → 看跌
            score -= 0.5

        if boll_pos < -2:  # 下轨以下
            score += 0.3
        elif boll_pos > 2:  # 上轨以上
            score -= 0.3

        signal = 'BUY' if score > 0.4 else 'SELL' if score < -0.3 else 'HOLD'
        return {'signal': signal, 'confidence': min(abs(score) + 0.2, 0.8), 'rsi': round(rsi, 1),
                'boll_position': round(boll_pos, 2)}

    def _grid_strategy(self, df: pd.DataFrame) -> Dict:
        """网格交易 - 区间震荡"""
        close = df['close'].values
        if len(close) < 60:
            return {'signal': 'HOLD', 'confidence': 0.5}

        # 60日区间
        high_60 = np.max(close[-60:])
        low_60 = np.min(close[-60:])
        mid = (high_60 + low_60) / 2
        current = close[-1]

        # 网格位置
        grid_layers = 5
        layer_size = (high_60 - low_60) / grid_layers
        current_layer = int((current - low_60) / (layer_size + 1e-10))
        current_layer = np.clip(current_layer, 0, grid_layers - 1)

        # 网格信号
        if current_layer <= 1:  # 低位 → 买入
            score = 0.6 - current_layer * 0.2
            signal = 'BUY'
        elif current_layer >= grid_layers - 2:  # 高位 → 卖出
            score = (current_layer - grid_layers + 2) * -0.2
            signal = 'SELL'
        else:
            score = 0
            signal = 'HOLD'

        return {'signal': signal, 'confidence': abs(score) + 0.3,
                'grid_layer': int(current_layer), 'grid_range': f'¥{low_60:.2f}~¥{high_60:.2f}'}

    def _momentum_strategy(self, df: pd.DataFrame) -> Dict:
        """动量策略"""
        close = df['close'].values
        if len(close) < 20:
            return {'signal': 'HOLD', 'confidence': 0.5}

        # 多周期动量
        mom_5d = (close[-1] / close[-5] - 1) if len(close) >= 5 else 0
        mom_10d = (close[-1] / close[-10] - 1) if len(close) >= 10 else 0
        mom_20d = (close[-1] / close[-20] - 1) if len(close) >= 20 else 0

        score = mom_5d * 0.5 + mom_10d * 0.3 + mom_20d * 0.2
        score = np.clip(score * 5, -0.8, 0.8)  # 放大

        signal = 'BUY' if score > 0.2 else 'SELL' if score < -0.2 else 'HOLD'
        return {'signal': signal, 'confidence': abs(score) + 0.2,
                'momentum_5d': round(mom_5d * 100, 2),
                'momentum_20d': round(mom_20d * 100, 2)}

    def ensemble(self, df: pd.DataFrame) -> Dict:
        """集成所有策略投票"""
        results = {}
        votes = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
        weighted = {'BUY': 0.0, 'SELL': 0.0, 'HOLD': 0.0}

        for name in self.STRATEGIES:
            r = self.analyze(df, name)
            results[name] = r
            votes[r['signal']] = votes.get(r['signal'], 0) + 1
            weighted[r['signal']] = weighted.get(r['signal'], 0) + r.get('confidence', 0.5)

        # 加权投票
        max_vote = max(votes.values())
        final = [k for k, v in votes.items() if v == max_vote]

        # 有一致性则高置信度
        agreement = max_vote / len(self.STRATEGIES)
        confidence = min(weighted.get(final[0], 0) / max_vote, 0.85) if max_vote > 0 else 0.5

        return {
            'final_signal': final[0],
            'confidence': round(confidence * (0.5 + agreement * 0.5), 3),
            'agreement': round(agreement, 2),
            'strategies': results,
            'vote_counts': votes,
        }


class BacktestAB:
    """A/B 回测 - 策略对比"""

    def __init__(self):
        self.results = {}

    def run(self, df: pd.DataFrame, strategy_a: str, strategy_b: str,
            initial_capital: float = 100000) -> Dict:
        """运行A/B回测对比"""
        engine = StrategyEngine()

        def simulate(strategy: str) -> Dict:
            capital = initial_capital
            position = 0
            trades = 0
            wins = 0
            peak = capital
            max_dd = 0

            for i in range(60, len(df)):
                chunk = df.iloc[i - 60:i]
                result = engine.analyze(chunk, strategy)
                price = chunk['close'].iloc[-1]

                if result['signal'] == 'BUY' and capital > price:
                    qty = int(capital * 0.3 / price)
                    position += qty
                    capital -= qty * price
                    trades += 1
                elif result['signal'] == 'SELL' and position > 0:
                    capital += position * price
                    position = 0
                    trades += 1

                total = capital + position * price
                peak = max(peak, total)
                dd = (peak - total) / peak
                max_dd = max(max_dd, dd)

            final_value = capital + position * df['close'].iloc[-1]
            ret = (final_value - initial_capital) / initial_capital

            return {
                'final_value': round(final_value, 2),
                'return': round(ret * 100, 2),
                'trades': trades,
                'max_drawdown': round(max_dd * 100, 2),
            }

        result_a = simulate(strategy_a)
        result_b = simulate(strategy_b)

        winner = 'A' if result_a['return'] > result_b['return'] else 'B'

        return {
            'strategy_a': {**result_a, 'name': strategy_a},
            'strategy_b': {**result_b, 'name': strategy_b},
            'winner': winner,
            'improvement': round(abs(result_a['return'] - result_b['return']), 2),
        }


if __name__ == '__main__':
    print("🧠 多策略引擎测试")
    engine = StrategyEngine()

    # 模拟数据
    np.random.seed(42)
    prices = np.cumsum(np.random.randn(200) * 2 + 0.02) + 100
    df = pd.DataFrame({'close': prices, 'open': prices * 0.99, 'high': prices * 1.01, 'low': prices * 0.99})

    print("\n策略投票:")
    result = engine.ensemble(df)
    print(f"  最终信号: {result['final_signal']} | 置信度: {result['confidence']:.1%}")
    print(f"  一致性: {result['agreement']:.0%}")
    print(f"  投票: {result['vote_counts']}")

    print("\nA/B回测测试:")
    ab = BacktestAB()
    ab_result = ab.run(df, 'trend', 'reversal')
    print(f"  🅰 {'trend':>10s}: {ab_result['strategy_a']['return']:+.1f}% | 回撤: {ab_result['strategy_a']['max_drawdown']:.1f}%")
    print(f"  🅱 {'reversal':>8s}: {ab_result['strategy_b']['return']:+.1f}% | 回撤: {ab_result['strategy_b']['max_drawdown']:.1f}%")
    print(f"  胜者: 策略{ab_result['winner']} | 差距: {ab_result['improvement']:.1f}%")
