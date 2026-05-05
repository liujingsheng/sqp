#!/usr/bin/env python3
"""
快速回测脚本 — 验证 P0/P1/P2 改进效果

策略: 滚动训练+预测
  窗口300天 → 预测未来5天方向 → 滑动5天 → 重复
  统计预测方向准确率

测试池: 贵州茅台、宁德时代、招商银行、恒瑞医药、立讯精密
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from src.sequence_tower import SequenceTower, get_best_device

TEST_STOCKS = [
    ('600519.SH', '贵州茅台'),
    ('300750.SZ', '宁德时代'),
    ('002475.SZ', '立讯精密'),
]

FORECAST_HORIZON = 5
TRAIN_DAYS = 200       # 缩短窗口加速
ROLLING_STEP = 10     # 大步长减少滚动次数


def load_data(symbol, days):
    """加载并处理数据"""
    from core.data_pipeline import DataPipeline
    pipe = DataPipeline()
    df = pipe.full_pipeline(symbol, days=days, add_context=True)
    if df is None or len(df) < 50:
        return None
    close = df['close'].values
    ret = pd.Series(close).shift(-FORECAST_HORIZON) / close - 1
    df['target_return'] = ret
    df['target_dir'] = (ret > 0.005).astype(float)
    return df


def rolling_backtest(symbol, name):
    """单股滚动回测"""
    print(f"\n{'='*60}")
    print(f"📊 {name} ({symbol})")
    print(f"{'='*60}")

    df = load_data(symbol, TRAIN_DAYS + 200)
    if df is None or len(df) < TRAIN_DAYS:
        print(f"  ❌ 数据不足")
        return None

    n_total = len(df)
    tower = SequenceTower(sequence_length=60, forecast_horizon=FORECAST_HORIZON,
                          hidden_size=64, feature_size=35, dropout=0.2)

    results = []

    for end in range(TRAIN_DAYS, n_total - FORECAST_HORIZON, ROLLING_STEP):
        start = end - TRAIN_DAYS
        train_df = df.iloc[start:end].reset_index(drop=True)

        try:
            tower.train(train_df, epochs=20, batch_size=32, learning_rate=0.003)
            pred, conf = tower.predict(train_df)

            cp = train_df['close'].values[-1]
            pred_ret = (pred[-1] - cp) / cp if cp > 0 else 0
            pred_dir = 1 if pred_ret > 0.005 else 0

            actual_dir = int(df['target_dir'].values[end])
            actual_ret = df['target_return'].values[end] if np.isfinite(df['target_return'].values[end]) else 0
            correct = 1 if pred_dir == actual_dir else 0

            results.append({'correct': correct, 'confidence': conf,
                           'pred_dir': pred_dir, 'actual_dir': actual_dir,
                           'pred_ret': pred_ret, 'actual_ret': actual_ret})

            if len(results) % 5 == 0:
                recent = results[-5:]
                acc = sum(r['correct'] for r in recent) / 5
                print(f"  [{end}/{n_total-FORECAST_HORIZON}] "
                      f"附近准确率: {acc:.0%} (共计{len(results)})")

        except Exception as e:
            print(f"  ⚠️ {end}: {str(e)[:60]}")
            continue

    if not results:
        print(f"  ❌ 无有效预测")
        return None

    df_r = pd.DataFrame(results)
    total = len(df_r)
    acc = df_r['correct'].mean()
    high_conf = df_r[df_r['confidence'] >= 0.6]
    low_conf = df_r[df_r['confidence'] < 0.6]

    stats = {
        'symbol': symbol, 'name': name,
        'total': total, 'correct': int(df_r['correct'].sum()),
        'accuracy': acc, 'avg_conf': df_r['confidence'].mean(),
        'high_acc': high_conf['correct'].mean() if len(high_conf) > 0 else 0,
        'low_acc': low_conf['correct'].mean() if len(low_conf) > 0 else 0,
        'high_n': len(high_conf), 'low_n': len(low_conf),
    }

    print(f"\n  ┌{'─'*38}┐")
    print(f"  │ {name} 回测结果{' '*(26-len(name))}│")
    print(f"  ├{'─'*38}┤")
    print(f"  │ 总预测: {total:>3d}次   正确: {int(df_r['correct'].sum()):>3d}次   "
          f"准确率: {acc:.1%} │")
    print(f"  │ 平均置信度: {stats['avg_conf']:.2f}                      │")
    if len(high_conf) > 0:
        print(f"  │ 高信(≥0.6): {stats['high_acc']:.1%} ({len(high_conf):>3d}次)             │")
    if len(low_conf) > 0:
        print(f"  │ 低信(<0.6): {stats['low_acc']:.1%} ({len(low_conf):>3d}次)             │")
    print(f"  └{'─'*38}┘")

    return stats


if __name__ == '__main__':
    dev = get_best_device()
    print("=" * 60)
    print("🏁 P0-P2 改进验证回测")
    print(f"  方法: 滚动训练+预测 ({TRAIN_DAYS}天窗口, {ROLLING_STEP}天步长)")
    print(f"  预测: {FORECAST_HORIZON}日方向 (涨幅>0.5%为涨)")
    print(f"  测试池: {len(TEST_STOCKS)}只股票")
    print(f"  设备: {dev}")
    print("=" * 60)

    all_stats = []
    for symbol, name in TEST_STOCKS:
        s = rolling_backtest(symbol, name)
        if s:
            all_stats.append(s)

    if all_stats:
        total_p = sum(s['total'] for s in all_stats)
        total_c = sum(s['correct'] for s in all_stats)
        wa = total_c / total_p if total_p > 0 else 0

        print(f"\n{'='*60}")
        print(f"🏆 最终汇总")
        print(f"{'='*60}")
        print(f"  测试股票: {len(all_stats)} 只")
        print(f"  总预测: {total_p} 次")
        print(f"  总正确: {total_c} 次")
        print(f"  🎯 综合准确率: {wa:.1%}")
        for s in all_stats:
            print(f"  {s['name']:>6s}: {s['accuracy']:.1%} "
                  f"(高信{s['high_acc']:.0%}/{s['high_n']}次 "
                  f"低信{s['low_acc']:.0%}/{s['low_n']}次)")
        print(f"{'='*60}")
