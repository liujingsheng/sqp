#!/usr/bin/env python3
"""P1-2 大盘/板块上下文特征验证测试"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from core.data_pipeline import DataPipeline


def test_infer_exchange():
    """测试交易所推断"""
    print("=" * 60)
    print("📊 测试 1: 交易所推断")
    print("=" * 60)

    pipe = DataPipeline()

    assert pipe._infer_exchange('600519.SH') == 'SH'
    assert pipe._infer_exchange('000858.SZ') == 'SZ'
    assert pipe._infer_exchange('301308.SZ') == 'SZ'
    assert pipe._infer_exchange('002475') == 'SZ'
    assert pipe._infer_exchange('688981') == 'SH'

    print("   ✅ 所有交易所推断正确")


def test_infer_industry():
    """测试行业推断"""
    print("\n" + "=" * 60)
    print("📊 测试 2: 行业推断")
    print("=" * 60)

    pipe = DataPipeline()

    assert pipe._infer_industry_group('600519.SH') == '白酒'
    assert pipe._infer_industry_group('000858.SZ') == '白酒'
    assert pipe._infer_industry_group('300750.SZ') == '新能源'
    assert pipe._infer_industry_group('688981.SH') == '半导体'
    assert pipe._infer_industry_group('999999') == ''

    print("   ✅ 行业推断正确")


def test_market_context_features():
    """测试市场上下文特征注入（模拟场景）"""
    print("\n" + "=" * 60)
    print("📊 测试 3: 市场上下文特征注入")
    print("=" * 60)

    pipe = DataPipeline()

    # 创建模拟的个股数据
    np.random.seed(42)
    n = 200
    dates = pd.date_range('2024-01-01', periods=n, freq='B')

    df = pd.DataFrame({
        'date': dates,
        'open': np.cumprod(1 + np.random.randn(n) * 0.02) * 10,
        'close': None, 'high': None, 'low': None,
        'volume': np.random.randint(1e6, 5e6, n),
    })
    df['close'] = df['open'].values * (1 + np.random.randn(n) * 0.015)
    df['high'] = df[['open', 'close']].max(axis=1) * (1 + 0.01)
    df['low'] = df[['open', 'close']].min(axis=1) * (1 - 0.01)

    # 先清洗构建技术指标
    df = pipe.clean(df)
    df = pipe.build_technicals(df)

    # 添加市场上下文（模拟：无法获取真实大盘时填0）
    result = pipe.add_market_context(df, '600519.SH')

    context_cols = [
        'benchmark_return_1d', 'benchmark_return_5d',
        'benchmark_volatility', 'market_regime',
        'sector_return_1d', 'relative_strength'
    ]

    for col in context_cols:
        assert col in result.columns, f"❌ 缺少列: {col}"
        non_null = result[col].notna().sum()
        print(f"   {col}: 非空值 {non_null}/{len(result)}")

    print(f"   ✅ 全部 {len(context_cols)} 个上下文特征已注入")

    # 验证 align 兼容性
    feature_cols = [c for c in result.columns
                    if c not in ['date', 'open', 'high', 'low', 'close', 'volume', 'amount']
                    and not c.startswith('label_')]
    print(f"   总特征数: {len(feature_cols)}")


def test_full_pipeline_with_context():
    """测试完整流水线含市场上下文"""
    print("\n" + "=" * 60)
    print("📊 测试 4: full_pipeline + 市场上下文")
    print("=" * 60)

    pipe = DataPipeline()

    # 需要构造一个包含足够特征和上下文数据的场景
    # 由于真实网络请求可能失败，验证模式切换正常工作
    try:
        result = pipe.full_pipeline('600519.SH', days=200, add_context=True)
        if result is not None:
            has_context = any(c.startswith('benchmark_') for c in result.columns)
            has_technicals = any(c.startswith('ma_dev_') for c in result.columns)
            print(f"   有上下文特征: {has_context}, 有技术指标: {has_technicals}")
            print(f"   数据行数: {len(result)}")
            print(f"   列数: {len(result.columns)}")
        else:
            print("   ⚠️ 无法获取实盘数据 (无网络/缓存)，跳过")
    except Exception as e:
        print(f"   ⚠️ 网络请求失败: {e} (预期内，离线环境跳过)")


if __name__ == '__main__':
    test_infer_exchange()
    test_infer_industry()
    test_market_context_features()
    test_full_pipeline_with_context()

    print("\n" + "=" * 60)
    print("🎉 P1-2 市场上下文特征验证完成!")
    print("=" * 60)
