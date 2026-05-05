#!/usr/bin/env python3
"""P0-1 特征扩维验证脚本"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from core.data_pipeline import DataPipeline
from src.sequence_tower import SequenceTower

def test_pipeline_feature_count():
    """验证 data_pipeline.build_technicals 产出 35维特征"""
    print("=" * 60)
    print("📊 测试 1: data_pipeline 特征维度")
    print("=" * 60)

    # 构造模拟数据
    dates = pd.date_range('2024-01-01', periods=200, freq='B')
    np.random.seed(42)
    df = pd.DataFrame({
        'date': dates,
        'open': np.cumprod(1 + np.random.randn(200) * 0.02) * 10,
        'high': None,
        'low': None,
        'close': None,
        'volume': np.random.randint(1e6, 5e6, 200),
        'amount': np.random.uniform(1e8, 5e8, 200),
    })
    df['close'] = df['open'].values * (1 + np.random.randn(200) * 0.015)
    df['high'] = df[['open', 'close']].max(axis=1) * (1 + np.abs(np.random.randn(200)) * 0.01)
    df['low'] = df[['open', 'close']].min(axis=1) * (1 - np.abs(np.random.randn(200)) * 0.01)

    pipe = DataPipeline()
    df2 = pipe.clean(df)
    df3 = pipe.build_technicals(df2)

    # 统计特征列
    feature_cols = [c for c in df3.columns
                    if c not in ['date', 'open', 'high', 'low', 'close', 'volume', 'amount']
                    and not c.startswith('label_')]

    print(f"   特征列数: {len(feature_cols)}")
    print(f"   特征列: {feature_cols}")
    assert len(feature_cols) >= 30, f"❌ 特征过少: {len(feature_cols)} (期望 ≥30)"
    print(f"   ✅ data_pipeline 特征维度达标 ({len(feature_cols)}维)")

    non_null = df3[feature_cols].notna().sum().min()
    print(f"   最小完整特征行数: {non_null}")
    return df3, feature_cols


def test_sequence_tower_feature_extraction():
    """验证 SequenceTower.extract_features 产出 35维"""
    print("\n" + "=" * 60)
    print("📊 测试 2: SequenceTower 特征提取 (方案 B: 本地计算)")
    print("=" * 60)

    np.random.seed(42)
    df = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=200, freq='B'),
        'open': np.cumprod(1 + np.random.randn(200) * 0.02) * 10,
        'volume': np.random.randint(1e6, 5e6, 200),
    })
    df['close'] = df['open'].values * (1 + np.random.randn(200) * 0.015)
    df['high'] = df[['open', 'close']].max(axis=1) * (1 + np.abs(np.random.randn(200)) * 0.01)
    df['low'] = df[['open', 'close']].min(axis=1) * (1 - np.abs(np.random.randn(200)) * 0.01)
    df['amount'] = df['volume'] * df['close']

    tower = SequenceTower()
    features = tower.extract_features(df)
    print(f"   特征矩阵形状: {features.shape}")
    assert features.shape[1] == 35, f"❌ 特征维度不为35: {features.shape[1]}"
    print(f"   ✅ SequenceTower 特征维度 = {features.shape[1]} (符合35维)")


def test_pipeline_to_tower_integration():
    """验证 pipeline 生成的特征能被 SequenceTower 直接使用"""
    print("\n" + "=" * 60)
    print("📊 测试 3: Pipeline → SequenceTower 集成 (方案 A)")
    print("=" * 60)

    # 先用 pipeline 生成特征
    df3, _ = test_pipeline_feature_count()
    df3 = df3.dropna().reset_index(drop=True)

    tower = SequenceTower()
    features = tower.extract_features(df3)
    print(f"   特征矩阵形状: {features.shape}")
    assert features.shape[1] == 35, f"❌ 集成特征维度不为35: {features.shape[1]}"
    print(f"   ✅ Pipeline → Tower 特征融合成功 ({features.shape[1]}维)")


def test_model_compatibility():
    """验证模型能接受 35维输入"""
    print("\n" + "=" * 60)
    print("📊 测试 4: 模型兼容性")
    print("=" * 60)

    np.random.seed(42)
    df = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=200, freq='B'),
        'open': np.cumprod(1 + np.random.randn(200) * 0.02) * 10,
        'volume': np.random.randint(1e6, 5e6, 200),
    })
    df['close'] = df['open'].values * (1 + np.random.randn(200) * 0.015)
    df['high'] = df[['open', 'close']].max(axis=1) * (1 + np.abs(np.random.randn(200)) * 0.01)
    df['low'] = df[['open', 'close']].min(axis=1) * (1 - np.abs(np.random.randn(200)) * 0.01)
    df['amount'] = df['volume'] * df['close']

    tower = SequenceTower(feature_size=35)
    model = tower.build_model(input_size=35)

    if model is not None:
        import torch
        dummy_input = torch.randn(1, 60, 35).to(tower.device)
        with torch.no_grad():
            out = model(dummy_input)
        print(f"   模型输入: [1, 60, 35], 输出: {list(out[0].shape)}")
        print(f"   ✅ 模型前向传播正常 (35维输入)")
    else:
        print(f"   ⚠️ 无 PyTorch，跳过模型测试")


if __name__ == '__main__':
    df3, feat_cols = test_pipeline_feature_count()
    test_sequence_tower_feature_extraction()
    test_pipeline_to_tower_integration()
    test_model_compatibility()

    print("\n" + "=" * 60)
    print("🎉 P0-1 特征扩维验证完成!")
    print("=" * 60)
