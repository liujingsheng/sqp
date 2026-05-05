#!/usr/bin/env python3
"""
完整回测 — 用改进后的模型跑量化指标
对比: 买卖信号 vs 买入持有
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import json

from core.data_pipeline import DataPipeline
from src.sequence_tower import SequenceTower


def run_backtest(symbol, name, test_days=120):
    """完整回测"""
    print(f"\n{'='*60}")
    print(f"📊 回测: {name} ({symbol})")
    print(f"{'='*60}")

    # 1. 加载数据并构建特征
    pipe = DataPipeline()
    df = pipe.full_pipeline(symbol, days=500 + test_days, add_context=True)
    if df is None or len(df) < 200:
        print("  ❌ 数据不足")
        return None

    close = df['close'].values
    dates = df['date'].values

    # 2. 加载新模型
    tower = SequenceTower(feature_size=35)
    code = symbol.split('.')[0]
    exchange = symbol.split('.')[1] if '.' in symbol else 'SH'
    model_path = Path('models') / f'{code}_{exchange}_sequence.pth'
    if not model_path.exists():
        print(f"  ❌ 模型不存在: {model_path}")
        return None
    tower.load(str(model_path))

    # 3. 滚动预测生成交易信号
    # 用最后 test_days 天做回测
    test_start = len(df) - test_days
    if test_start < 200:
        test_start = 200

    trades = []
    balance = 100000  # 10万初始
    shares = 0
    buy_count = 0
    sell_count = 0
    wins = 0
    losses = 0

    step = 5

    for end in range(test_start, len(df) - 5, step):
        train_df = df.iloc[:end].reset_index(drop=True)
        try:
            pred, conf = tower.predict(train_df)

            cp = float(train_df['close'].values[-1])
            pred_5d = float(pred[-1])
            pred_return = (pred_5d - cp) / cp

            # 信号: 预期收益>2% 且置信度>=0.5 → 买入
            signal = 'BUY' if pred_return > 0.02 and conf >= 0.5 else \
                     'SELL' if pred_return < -0.02 and conf >= 0.5 else 'HOLD'

            # 记录这次信号后5天的实际收益
            future_idx = min(end + 5, len(df) - 1)
            actual_return = (df['close'].values[future_idx] - cp) / cp

            trades.append({
                'date': str(df['date'].values[end])[:10],
                'price': round(cp, 2),
                'signal': signal,
                'confidence': round(conf, 3),
                'pred_return': round(pred_return, 4),
                'actual_return': round(actual_return, 4),
            })

            # 简单交易模拟（每次全仓）
            if signal == 'BUY':
                shares = balance / cp
                balance = 0
                buy_count += 1
            elif signal == 'SELL' and shares > 0:
                balance = shares * cp
                shares = 0
                sell_count += 1

            # 评估上次买入后的盈亏
            if len(trades) >= 2 and trades[-2]['signal'] == 'BUY':
                if trades[-1]['actual_return'] > 0:
                    wins += 1
                else:
                    losses += 1

        except Exception as e:
            continue

    # 最终持仓结算
    if shares > 0:
        balance = shares * float(df['close'].values[-1])
        shares = 0

    # 买入持有收益
    buy_hold_return = (close[-1] - close[test_start]) / close[test_start]

    # 策略收益
    initial = 100000
    strategy_return = (balance - initial) / initial

    # 胜率
    total_trades = wins + losses
    win_rate = wins / total_trades if total_trades > 0 else 0

    # 夏普比率（简化）
    returns = [t['actual_return'] for t in trades if t['actual_return'] != 0]
    sharpe = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252) if len(returns) > 0 else 0

    # 最大回撤
    equity = [100000]
    for t in trades:
        if t['signal'] == 'BUY':
            equity.append(equity[-1] * (1 + t['actual_return']) if len(equity) > 0 else 100000)
        else:
            equity.append(equity[-1])
    equity_series = np.array(equity)
    peak = np.maximum.accumulate(equity_series)
    drawdown = (equity_series - peak) / peak
    max_dd = drawdown.min()

    result = {
        'symbol': symbol, 'name': name,
        'test_period': str(df['date'].values[test_start])[:10] + '->' + str(df['date'].values[-1])[:10],
        'days': len(trades) * step,
        'buy_hold_return': round(buy_hold_return, 4),
        'strategy_return': round(strategy_return, 4),
        'win_rate': round(win_rate, 4),
        'total_signals': len(trades),
        'buy_signals': buy_count,
        'sell_signals': sell_count,
        'sharpe_ratio': round(sharpe, 3),
        'max_drawdown': round(max_dd, 4),
        'wins': wins,
        'losses': losses,
    }

    print(f"\n  {'='*40}")
    print(f"  {name} 回测报告")
    print(f"  {'='*40}")
    print(f"  回测期: {result['test_period']} ({result['days']}天)")
    print(f"  总信号: {result['total_signals']} (买入{result['buy_signals']}, 卖出{result['sell_signals']})")
    print(f"  胜率: {result['win_rate']:.1%} ({wins}胜/{losses}负)")
    print(f"  策略收益: {result['strategy_return']:+.2%}")
    print(f"  买入持有: {result['buy_hold_return']:+.2%}")
    print(f"  夏普比率: {result['sharpe_ratio']}")
    print(f"  最大回撤: {result['max_drawdown']:.2%}")
    print(f"  {'='*40}")

    return result


if __name__ == '__main__':
    test_stocks = [
        ('600519.SH', '贵州茅台'),
        ('300750.SZ', '宁德时代'),
        ('002475.SZ', '立讯精密'),
    ]

    results = []
    for symbol, name in test_stocks:
        r = run_backtest(symbol, name, test_days=90)
        if r:
            results.append(r)

    if results:
        print(f"\n{'='*60}")
        print(f"🏆 综合回测报告")
        print(f"{'='*60}")

        for r in results:
            print(f"  {r['name']:>6s}: 胜率{r['win_rate']:.0%} "
                  f"收益{r['strategy_return']:+.2%} "
                  f"(vs买入持有{r['buy_hold_return']:+.2%}) "
                  f"夏普{r['sharpe_ratio']:.2f} "
                  f"回撤{r['max_drawdown']:.2%}")

        avg_win_rate = np.mean([r['win_rate'] for r in results])
        avg_return = np.mean([r['strategy_return'] for r in results])
        avg_sharpe = np.mean([r['sharpe_ratio'] for r in results])
        print(f"\n  平均胜率: {avg_win_rate:.1%}")
        print(f"  平均收益: {avg_return:+.2%}")
        print(f"  平均夏普: {avg_sharpe:.2f}")
        print(f"{'='*60}")
