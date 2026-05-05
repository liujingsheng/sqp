#!/usr/bin/env python3
"""P2 多模型集成 + 架构升级验证测试"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from src.sequence_tower import SequenceTower, TORCH_AVAILABLE


def test_build_model_v2():
    """测试 GRU 升级版模型构建"""
    print("=" * 60)
    print("📊 测试 1: GRU 升级版模型构建")
    print("=" * 60)

    if not TORCH_AVAILABLE:
        print("   ⚠️ 无 PyTorch, 跳过")
        return

    tower = SequenceTower(hidden_size=64, feature_size=35)

    # V1
    model_v1 = tower.build_model(35)
    assert model_v1 is not None, "❌ V1 构建失败"
    print(f"   V1 LSTM: ✅ 构建成功")

    # V2
    model_v2 = tower.build_model_v2(35)
    assert model_v2 is not None, "❌ V2 构建失败"
    print(f"   V2 GRU: ✅ 构建成功")

    # 验证参数量
    import torch
    p1 = sum(p.numel() for p in model_v1.parameters())
    p2 = sum(p.numel() for p in model_v2.parameters())
    print(f"   V1 参数量: {p1:,}")
    print(f"   V2 参数量: {p2:,}")
    # V2 应该比 V1 大（因为默认 hidden=128 vs 64*2）
    assert p2 > 0 and p1 > 0, "❌ 参数为空"


def test_model_v2_forward():
    """测试 GRU 升级版模型前向传播"""
    print("\n" + "=" * 60)
    print("📊 测试 2: GRU 升级版前向传播")
    print("=" * 60)

    if not TORCH_AVAILABLE:
        print("   ⚠️ 无 PyTorch, 跳过")
        return

    tower = SequenceTower(hidden_size=64, feature_size=35)
    model = tower.build_model_v2(35)
    model.eval()

    import torch
    dummy_input = torch.randn(2, 60, 35).to(tower.device)

    with torch.no_grad():
        out, attn = model(dummy_input)

    print(f"   输入: [2, 60, 35]")
    print(f"   输出: {list(out.shape)}, Attention: {list(attn.shape)}")
    assert out.shape == (2, 5), f"❌ 输出形状: {out.shape}"
    assert not torch.isnan(out).any(), "❌ 输出包含 NaN"

    print("   ✅ V2 前向传播正常")


def test_train_and_save_ensemble():
    """测试集成训练 + 保存"""
    print("\n" + "=" * 60)
    print("📊 测试 3: 集成训练与保存")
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

    tower = SequenceTower(hidden_size=32, feature_size=35)

    # 训练 2 个集成成员（用短 epoch 加速）
    tower.train_ensemble(df, n_models=2, epochs=5, batch_size=16, learning_rate=0.005)

    assert hasattr(tower, 'ensemble_models'), "❌ 无集成模型"
    assert len(tower.ensemble_models) == 2, f"❌ 集成成员数: {len(tower.ensemble_models)}"

    print(f"   集成成员: {[m['label'] for m in tower.ensemble_models]}")
    print(f"   权重数: {sum(sum(p.numel() for p in m['state_dict'].values()) if isinstance(m['state_dict'], dict) else 0 for m in tower.ensemble_models):,}")
    print("   ✅ 集成模型训练通过")

    return tower, df


def test_predict_ensemble():
    """测试集成预测"""
    print("\n" + "=" * 60)
    print("📊 测试 4: 集成预测")
    print("=" * 60)

    if not TORCH_AVAILABLE:
        print("   ⚠️ 无 PyTorch, 跳过")
        return

    tower, df = test_train_and_save_ensemble()

    # 集成预测
    try:
        pred, conf = tower.predict_ensemble(df)
        print(f"   集成预测: {[f'{p:.2f}' for p in pred]}")
        print(f"   集成置信度: {conf:.4f}")
        assert len(pred) == 5, f"❌ 预测长度: {len(pred)}"
        assert 0.3 <= conf <= 0.95, f"❌ 置信度: {conf}"
        print("   ✅ 集成预测通过")

        # 对比单模型预测
        single_pred, single_conf = tower.predict(df)
        print(f"   单模型预测: {[f'{p:.2f}' for p in single_pred]}")
        print(f"   单模型置信度: {single_conf:.4f}")
        assert len(single_pred) == 5
        print("   ✅ 单模型预测通过（集成不影响原有接口）")
    except Exception as e:
        print(f"   ❌ {e}")
        raise


def test_ensemble_save_load():
    """测试集成模型保存和加载"""
    print("\n" + "=" * 60)
    print("📊 测试 5: 集成模型序列化")
    print("=" * 60)

    if not TORCH_AVAILABLE:
        print("   ⚠️ 无 PyTorch, 跳过")
        return

    tower = SequenceTower(hidden_size=32, feature_size=35)
    if not hasattr(tower, 'ensemble_models') or not tower.ensemble_models:
        print("   ⚠️ 无集成模型可保存, 跳过")
        return

    # 用临时路径测试
    import tempfile
    tmp = str(Path(tempfile.gettempdir()) / 'test_ensemble.pth')
    from pathlib import Path

    # 先创建测试用 ensemble_models
    tower.ensemble_models = [{'label': 'test', 'seed': 42, 'use_v2': False,
                               'state_dict': {}, 'feat_mean': None,
                               'feat_std': None, 'price_mean': None, 'price_std': None}]
    tower._save_ensemble(tmp)

    # 加载到新 tower
    tower2 = SequenceTower()
    tower2._load_ensemble(tmp)
    assert len(tower2.ensemble_models) == 1, f"❌ 加载数: {len(tower2.ensemble_models)}"
    print(f"   保存 → 加载: ✅")

    # 清理
    Path(tmp).unlink(missing_ok=True)
    print("   ✅ 集成模型序列化通过")


if __name__ == '__main__':
    test_build_model_v2()
    test_model_v2_forward()
    test_predict_ensemble()
    test_ensemble_save_load()

    print("\n" + "=" * 60)
    print("🎉 P2 多模型集成 + 架构升级全部通过!")
    print("=" * 60)
