#!/usr/bin/env python3
"""P0-3 置信度校准验证测试"""
import sys, os, sqlite3
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from tempfile import NamedTemporaryFile
from datetime import datetime
from src.predictor import StockPredictor
from src.sequence_tower import SequenceTower


def test_calibrate_binning():
    """测试分桶校准器的正确性"""
    print("=" * 60)
    print("📊 测试 1: 分桶校准逻辑")
    print("=" * 60)

    from src.predictor import StockPredictor as SP
    # 模拟 100 条校准记录
    np.random.seed(42)
    records = []

    # 低置信度 (0.3-0.5): 真实准确率 ~55%
    for _ in range(30):
        conf = np.random.uniform(0.3, 0.5)
        correct = 1 if np.random.random() < 0.55 else 0
        records.append((conf, correct))

    # 中等置信度 (0.5-0.7): 真实准确率 ~65%
    for _ in range(40):
        conf = np.random.uniform(0.5, 0.7)
        correct = 1 if np.random.random() < 0.65 else 0
        records.append((conf, correct))

    # 高置信度 (0.7-0.95): 真实准确率 ~75%
    for _ in range(30):
        conf = np.random.uniform(0.7, 0.95)
        correct = 1 if np.random.random() < 0.75 else 0
        records.append((conf, correct))

    # 测试校准器
    cal = SP._binning_calibrate

    # 测试高置信度输入
    cal_high = cal(0.88, records, records)
    print(f"   原始 0.88 → 校准后 {cal_high:.3f}")
    assert cal_high < 0.88, "❌ 高置信度应该被下调"
    assert cal_high > 0.50, "❌ 不应下调太多"

    # 测试低置信度输入
    cal_low = cal(0.3, records, records)
    print(f"   原始 0.30 → 校准后 {cal_low:.3f}")
    assert cal_low > 0.3, "❌ 低置信度可以上调"

    # 测试边界值
    cal_min = cal(0.05, records, records)
    print(f"   原始 0.05 → 校准后 {cal_min:.3f}")
    assert cal_min >= 0.1, "❌ 不应低于0.1"

    cal_max = cal(0.99, records, records)
    print(f"   原始 0.99 → 校准后 {cal_max:.3f}")
    assert cal_max <= 0.95, "❌ 不应超过0.95"

    print("   ✅ 分桶校准逻辑验证通过")


def test_calibrate_fallback():
    """测试无历史数据时的降级策略"""
    print("\n" + "=" * 60)
    print("📊 测试 2: 降级策略")
    print("=" * 60)

    from src.predictor import StockPredictor as SP

    # 空记录
    cal = SP._binning_calibrate(0.8, [], [])
    print(f"   空记录 0.80 → 校准后 {cal:.3f}")
    assert 0.2 <= cal <= 0.95, f"❌ 降级值越界: {cal}"

    # platt fallback
    pfb = SP._platt_fallback
    assert pfb(0.5) <= 0.92
    assert pfb(0.99) <= 0.92
    assert pfb(0.3) >= 0.3

    print("   ✅ 降级策略通过")


def test_confidence_range():
    """测试置信度输出范围约束"""
    print("\n" + "=" * 60)
    print("📊 测试 3: 置信度范围约束")
    print("=" * 60)

    import warnings
    warnings.filterwarnings('ignore')

    # 用模拟数据测试 _calculate_confidence
    np.random.seed(42)
    df = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=200, freq='B'),
        'open': np.cumprod(1 + np.random.randn(200) * 0.02) * 10,
        'high': None, 'low': None, 'close': None,
        'volume': np.random.randint(1e6, 5e6, 200),
    })
    df['close'] = df['open'].values * (1 + np.random.randn(200) * 0.015)
    df['high'] = df[['open', 'close']].max(axis=1) * (1 + 0.01)
    df['low'] = df[['open', 'close']].min(axis=1) * (1 - 0.01)

    # 加一些 pipeline 特征
    from core.data_pipeline import DataPipeline
    pipe = DataPipeline()
    df = pipe.clean(df)
    df = pipe.build_technicals(df)

    tower = SequenceTower()
    conf = tower._calculate_confidence(df)
    print(f"   输出置信度: {conf:.4f}")
    assert 0.35 <= conf <= 0.95, f"❌ 置信度越界: {conf}"
    print("   ✅ 置信度范围约束通过")

    # 测试仅有 OHLCV 时（无 pipeline 特征）
    df2 = df[['date', 'open', 'high', 'low', 'close', 'volume']].copy()
    conf2 = tower._calculate_confidence(df2)
    print(f"   仅有OHLCV时输出: {conf2:.4f}")
    assert 0.35 <= conf2 <= 0.95, f"❌ 置信度越界: {conf2}"
    print("   ✅ 无特征情况置信度范围通过")


def test_calibrate_consistency():
    """测试重复校准的稳定性"""
    print("\n" + "=" * 60)
    print("📊 测试 4: 校准稳定性")
    print("=" * 60)

    from src.predictor import StockPredictor as SP

    records = [(0.6, 1), (0.55, 1), (0.7, 0), (0.5, 1), (0.65, 0)] * 10

    prev = None
    for raw_conf in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        cal = SP._binning_calibrate(raw_conf, records, records)
        print(f"   原始 {raw_conf:.1f} → {cal:.3f}")
        if prev is not None:
            assert cal >= prev - 0.05, f"❌ 单调性被破坏: {prev:.3f} → {cal:.3f}"
        prev = cal

    print("   ✅ 校准单调性通过")


if __name__ == '__main__':
    test_calibrate_binning()
    test_calibrate_fallback()
    test_confidence_range()
    test_calibrate_consistency()

    print("\n" + "=" * 60)
    print("🎉 P0-3 置信度校准全部通过!")
    print("=" * 60)
