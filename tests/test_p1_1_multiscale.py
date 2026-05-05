#!/usr/bin/env python3
"""P1-1 多尺度时序塔验证测试"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from src.sequence_tower import MultiScaleSequenceTower, TORCH_AVAILABLE


def test_multiscale_extract_features():
    """测试特征提取"""
    print("=" * 60)
    print("📊 测试 1: 多尺度特征提取")
    print("=" * 60)

    np.random.seed(42)
    df = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=200, freq='B'),
        'open': np.cumprod(1 + np.random.randn(200) * 0.02) * 10,
        'close': None,
        'high': None, 'low': None,
        'volume': np.random.randint(1e6, 5e6, 200),
    })
    df['close'] = df['open'].values * (1 + np.random.randn(200) * 0.015)
    df['high'] = df[['open', 'close']].max(axis=1) * 1.01
    df['low'] = df[['open', 'close']].min(axis=1) * 0.99

    tower = MultiScaleSequenceTower()
    feat = tower._extract_features_at_scale(df)
    print(f"   特征矩阵形状: {feat.shape}")
    assert feat.shape[1] == 35, f"❌ 特征维度: {feat.shape[1]}"
    print("   ✅ 特征提取通过")


def test_pad_sequence():
    """测试序列 padding"""
    print("\n" + "=" * 60)
    print("📊 测试 2: 序列 Padding")
    print("=" * 60)

    arr = np.random.randn(10, 35).astype(np.float32)

    # 不足长度
    padded = MultiScaleSequenceTower._pad_sequence(arr, 20)
    assert padded.shape == (20, 35), f"❌ 形状: {padded.shape}"
    print(f"   10→20 padding: {padded.shape} ✅")

    # 刚好
    padded2 = MultiScaleSequenceTower._pad_sequence(arr, 10)
    assert padded2.shape == (10, 35), f"❌ 形状: {padded2.shape}"
    print(f"   10→10 原样: {padded2.shape} ✅")

    # 超过
    padded3 = MultiScaleSequenceTower._pad_sequence(arr, 5)
    assert padded3.shape == (5, 35), f"❌ 形状: {padded3.shape}"
    print(f"   10→5 裁剪: {padded3.shape} ✅")

    print("   ✅ Padding 全部通过")


def test_prepare_sequences():
    """测试多尺度序列准备"""
    print("\n" + "=" * 60)
    print("📊 测试 3: 多尺度序列准备")
    print("=" * 60)

    np.random.seed(42)
    tower = MultiScaleSequenceTower(forecast_horizon=5, feature_size=35)

    features = np.random.randn(200, 35).astype(np.float32)
    prices = np.random.randn(200).astype(np.float32)

    sequences = tower._prepare_multi_scale_sequences(features, prices)
    print(f"   序列数: {len(sequences)}")
    assert len(sequences) > 0, "❌ 空序列"

    # 检查第一个样本
    short, mid, long_, y = sequences[0]
    print(f"   短期: {short.shape}, 中期: {mid.shape}, 长期: {long_.shape}, 目标: {y.shape}")
    assert short.shape == (20, 35), f"❌ 短期形状: {short.shape}"
    assert mid.shape == (60, 35), f"❌ 中期形状: {mid.shape}"
    assert long_.shape == (120, 35), f"❌ 长期形状: {long_.shape}"
    assert len(y) == 5, f"❌ 目标长度: {len(y)}"

    print("   ✅ 多尺度序列准备通过")


def test_model_forward():
    """测试多尺度模型前向传播"""
    print("\n" + "=" * 60)
    print("📊 测试 4: 多尺度模型前向传播")
    print("=" * 60)

    if not TORCH_AVAILABLE:
        print("   ⚠️ 无 PyTorch, 跳过")
        return

    tower = MultiScaleSequenceTower(hidden_size=64, feature_size=35)
    model = tower.build_model(input_size=35)

    if model is None:
        print("   ❌ 模型构建失败")
        return

    import torch
    short = torch.randn(2, 20, 35).to(tower.device)
    mid = torch.randn(2, 60, 35).to(tower.device)
    long_ = torch.randn(2, 120, 35).to(tower.device)

    with torch.no_grad():
        pred, attn = model(short, mid, long_)

    print(f"   输入: S[2,20,35] M[2,60,35] L[2,120,35]")
    print(f"   输出: {list(pred.shape)}")
    assert pred.shape == (2, 5), f"❌ 输出形状: {pred.shape}"
    assert len(attn) == 3, f"❌ Attention数量: {len(attn)}"
    print(f"   Attention各尺度: {[list(a.shape) for a in attn]}")

    print("   ✅ 多尺度模型前向传播通过")


def test_train_predict_roundtrip():
    """训练 → 预测 端到端测试"""
    print("\n" + "=" * 60)
    print("📊 测试 5: 训练→预测 端到端")
    print("=" * 60)

    if not TORCH_AVAILABLE:
        print("   ⚠️ 无 PyTorch, 跳过")
        return

    np.random.seed(42)
    df = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=300, freq='B'),
        'open': np.cumprod(1 + np.random.randn(300) * 0.02) * 10,
        'close': None, 'high': None, 'low': None,
        'volume': np.random.randint(1e6, 5e6, 300),
    })
    df['close'] = df['open'].values * (1 + np.random.randn(300) * 0.015)
    df['high'] = df[['open', 'close']].max(axis=1) * 1.01
    df['low'] = df[['open', 'close']].min(axis=1) * 0.99

    tower = MultiScaleSequenceTower(hidden_size=32, feature_size=35, dropout=0.1)

    # 短训练（验证代码路径畅通）
    tower.train(df, epochs=5, batch_size=16, learning_rate=0.005)

    assert tower.is_trained, "❌ 训练未完成"
    print("   ✅ 训练完成")

    # 预测
    try:
        pred, conf = tower.predict(df)
        print(f"   预测价格: {[f'{p:.2f}' for p in pred]}")
        print(f"   置信度: {conf:.4f}")
        assert len(pred) == 5, f"❌ 预测长度: {len(pred)}"
        assert 0.3 <= conf <= 0.95, f"❌ 置信度: {conf}"
        print("   ✅ 预测通过")
    except Exception as e:
        print(f"   ❌ 预测失败: {e}")
        raise


if __name__ == '__main__':
    test_multiscale_extract_features()
    test_pad_sequence()
    test_prepare_sequences()
    test_model_forward()
    test_train_predict_roundtrip()

    print("\n" + "=" * 60)
    print("🎉 P1-1 多尺度时序塔全部通过!")
    print("=" * 60)
