#!/usr/bin/env python3
"""
P4: Purged Walk-Forward 回测引擎
解决前视偏差: 训练/验证/测试按时间切分，含 embargo 间隔
"""
import sys, os, json, time
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).parent.parent))


class WalkForwardBacktest:
    """
    Purged Walk-Forward 回测
    每次只用预测日之前的数据训练，防止前视偏差
    """

    def __init__(self, capital: float = 100000, n_splits: int = 5,
                 train_window: int = 365, test_window: int = 60,
                 embargo_days: int = 10):
        """
        Args:
            capital: 初始资金
            n_splits: 切分次数
            train_window: 每次训练用多少天数据
            test_window: 每次测试多少天
            embargo_days: 训练/测试之间的隔离天数
        """
        self.capital = capital
        self.n_splits = n_splits
        self.train_window = train_window
        self.test_window = test_window
        self.embargo_days = embargo_days

        self.commission = 0.00025
        self.stamp_tax = 0.001  # 仅卖出
        self.slippage = 0.001

    def generate_splits(self, total_days: int) -> List[Tuple[int, int, int]]:
        """
        生成 walk-forward 切分

        Returns:
            [(train_end, test_start, test_end), ...] 按时间排序
        """
        splits = []
        available = total_days - self.train_window - self.test_window - self.embargo_days

        if available <= 0:
            # 数据不够做 walk-forward, 做一次简单切分
            train_end = total_days - self.test_window - self.embargo_days
            if train_end > self.train_window:
                splits.append((train_end, train_end + self.embargo_days, total_days))
            return splits

        step = max(1, available // self.n_splits)

        for i in range(self.n_splits):
            train_end = self.train_window + i * step
            test_start = train_end + self.embargo_days
            test_end = min(test_start + self.test_window, total_days)

            if test_start >= total_days or test_end <= test_start:
                break
            splits.append((train_end, test_start, test_end))

        return splits

    def run(self, symbol: str, price_df, predictor_fn, n_splits: int = None) -> Dict:
        """
        执行 walk-forward 回测

        Args:
            symbol: 股票代码
            price_df: 完整价格数据 DataFrame
            predictor_fn: 预测函数 f(df) -> {'signal': str, 'confidence': float, 'target_price': float}
            n_splits: 切分次数(覆盖默认)

        Returns:
            回测结果 dict
        """
        if n_splits:
            self.n_splits = n_splits

        n = len(price_df)
        splits = self.generate_splits(n)

        if not splits:
            return self._empty_result(symbol)

        results_per_split = []
        all_trades = []
        capital_curve = [self.capital]

        current_capital = self.capital
        last_test_end = 0

        for split_idx, (train_end, test_start, test_end) in enumerate(splits):
            # 确保不重叠
            if test_start <= last_test_end:
                test_start = last_test_end + 1
            if test_end <= test_start:
                continue

            train_df = price_df.iloc[max(0, train_end - self.train_window):train_end].copy()
            test_df = price_df.iloc[test_start:test_end].copy()

            if len(train_df) < 60 or len(test_df) < 5:
                continue

            # 在这个 split 内模拟交易
            split_result = self._simulate_split(
                symbol, train_df, test_df, predictor_fn,
                current_capital, split_idx
            )

            results_per_split.append(split_result)
            all_trades.extend(split_result['trades'])
            current_capital = split_result['final_capital']
            capital_curve.append(current_capital)
            last_test_end = test_end

        # 汇总统计
        return self._summarize(symbol, results_per_split, all_trades, capital_curve)

    def _simulate_split(self, symbol, train_df, test_df, predictor_fn,
                        capital, split_idx) -> Dict:
        """单个 split 的模拟交易"""
        cash = capital
        shares = 0
        entry_price = 0
        high_price = 0
        trades = []
        signal = 'HOLD'
        confidence = 0.0

        close_prices = test_df['close'].values
        n = len(close_prices)

        for i in range(n):
            price = float(close_prices[i])

            if shares > 0:
                high_price = max(high_price, price)

            # 每 3 天更新一次预测
            if i % 3 == 0 or i == 0:
                try:
                    # 用训练数据 + 已发生的测试数据做预测
                    hist_df = train_df.copy()
                    if i > 0:
                        hist_df = pd.concat([hist_df, test_df.iloc[:i+1]])
                    result = predictor_fn(hist_df)
                    signal = result.get('signal', 'HOLD')
                    confidence = result.get('confidence', 0.5)
                except Exception:
                    pass

            # 止损 -8%
            if shares > 0 and high_price > 0:
                dd = (price - high_price) / high_price
                if dd < -0.08:
                    rev = shares * price * (1 - self.slippage - self.commission - self.stamp_tax)
                    cash += rev
                    trades.append({'type': 'STOP', 'price': price, 'shares': shares, 'reason': f'dd={dd:+.1%}'})
                    shares = 0
                    entry_price = 0
                    high_price = 0
                    continue

            # 止盈 +15%
            if shares > 0 and entry_price > 0:
                gain = (price - entry_price) / entry_price
                if gain > 0.15:
                    rev = shares * price * (1 - self.slippage - self.commission - self.stamp_tax)
                    cash += rev
                    trades.append({'type': 'PROFIT', 'price': price, 'shares': shares, 'gain': f'{gain:+.1%}'})
                    shares = 0
                    entry_price = 0
                    high_price = 0
                    continue

            # 买入
            if signal == 'BUY' and shares == 0 and cash > 5000 and confidence >= 0.30:
                use = cash * 0.5
                bp = price * (1 + self.slippage)
                s = int(use / (bp * 100)) * 100
                if s >= 100:
                    cost = s * bp * (1 + self.commission)
                    if cost <= cash:
                        cash -= cost
                        shares = s
                        entry_price = price
                        high_price = price
                        trades.append({'type': 'BUY', 'price': price, 'shares': s, 'conf': confidence})

            # 卖出
            if signal == 'SELL' and shares > 0 and confidence >= 0.40:
                rev = shares * price * (1 - self.slippage - self.commission - self.stamp_tax)
                cash += rev
                trades.append({'type': 'SELL', 'price': price, 'shares': shares})
                shares = 0
                entry_price = 0
                high_price = 0

        # 清仓
        if shares > 0:
            last_px = float(close_prices[-1])
            cash += shares * last_px * (1 - self.commission - self.stamp_tax)

        ret = (cash - capital) / capital if capital > 0 else 0
        return {
            'split': split_idx,
            'return': ret,
            'final_capital': cash,
            'trades': trades,
            'n_trades': len(trades),
        }

    def _summarize(self, symbol, split_results, all_trades, capital_curve) -> Dict:
        """汇总统计"""
        if not split_results:
            return self._empty_result(symbol)

        returns = [r['return'] for r in split_results]
        avg_ret = np.mean(returns)
        win_rate = sum(1 for r in returns if r > 0) / len(returns)

        # 夏普比率
        if len(returns) >= 3:
            sharpe = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(len(returns))
        else:
            sharpe = 0.0

        # 最大回撤
        peak = capital_curve[0]
        max_dd = 0.0
        for v in capital_curve:
            peak = max(peak, v)
            dd = (v - peak) / peak
            max_dd = min(max_dd, dd)

        # Bootstrap 显著性检验
        n_boot = 500
        boot_means = []
        for _ in range(n_boot):
            shuffled = np.random.choice(returns, size=len(returns), replace=True)
            boot_means.append(np.mean(shuffled))
        p_value = (sum(1 for m in boot_means if m <= 0) + 1) / (n_boot + 1)

        return {
            'symbol': symbol,
            'n_splits': len(split_results),
            'avg_return': avg_ret,
            'win_rate': win_rate,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_dd,
            'total_trades': len(all_trades),
            'p_value': p_value,  # <0.05 = 统计显著
            'significant': p_value < 0.05,
            'split_returns': returns,
            'buy_count': sum(1 for t in all_trades if t['type'] == 'BUY'),
            'sell_count': sum(1 for t in all_trades if t['type'] in ('SELL', 'STOP', 'PROFIT')),
        }

    def _empty_result(self, symbol) -> Dict:
        return {
            'symbol': symbol, 'n_splits': 0, 'avg_return': 0.0,
            'win_rate': 0.0, 'sharpe_ratio': 0.0, 'max_drawdown': 0.0,
            'total_trades': 0, 'p_value': 1.0, 'significant': False,
            'split_returns': [], 'buy_count': 0, 'sell_count': 0,
        }


def run_walk_forward(symbols: List[str], predictor_builder,
                     capital: float = 100000, n_splits: int = 3) -> List[Dict]:
    """
    批量 walk-forward 回测

    Args:
        symbols: 股票列表
        predictor_builder: 构建预测器的函数 f() -> predictor with predict(df) method
        capital: 初始资金
        n_splits: 切分次数
    """
    from data_loader import DataLoader

    loader = DataLoader(cache_dir='data')
    wf = WalkForwardBacktest(capital=capital, n_splits=n_splits)
    results = []

    for symbol in symbols:
        df = loader.load_price_data(symbol, days=730)
        if df is None or len(df) < 200:
            continue

        def predict_fn(hist_df):
            try:
                pred = predictor_builder()
                result = pred.predict(symbol, df=hist_df, backtest_mode=True,
                                     use_multi_agent=False)
                return {
                    'signal': result.signal if hasattr(result, 'signal') else 'HOLD',
                    'confidence': result.confidence if hasattr(result, 'confidence') else 0.5,
                    'target_price': result.predicted_prices[-1] if hasattr(result, 'predicted_prices') and len(result.predicted_prices) > 0 else 0,
                }
            except Exception:
                return {'signal': 'HOLD', 'confidence': 0.5}

        r = wf.run(symbol, df, predict_fn, n_splits=n_splits)
        results.append(r)

    return results


if __name__ == '__main__':
    # 快速测试
    print('Walk-Forward Backtest Engine P4')
    wf = WalkForwardBacktest(n_splits=3)
    splits = wf.generate_splits(500)
    print(f'Splits: {splits}')
