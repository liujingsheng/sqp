#!/usr/bin/env python3
"""P1-3 动态融合权重验证测试"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from src.fusion_model import FusionModel


def test_performance_tracking():
    """测试历史表现跟踪"""
    print("=" * 60)
    print("📊 测试 1: 历史表现跟踪")
    print("=" * 60)

    model = FusionModel()

    # 记录一些表现
    for i in range(30):
        model.update_performance('sequence', correct=(i % 2 == 0), confidence=0.7)
        model.update_performance('factor', correct=True, confidence=0.6)

    acc_seq = model.get_tower_recent_accuracy('sequence', window=20)
    acc_fac = model.get_tower_recent_accuracy('factor', window=20)

    print(f"   Sequence 准确率: {acc_seq:.2f} (期望 ~0.50)")
    print(f"   Factor 准确率: {acc_fac:.2f} (期望 ~1.00)")
    assert 0.4 <= acc_seq <= 0.6, f"❌ sequence准确率异常: {acc_seq}"
    assert acc_fac > 0.8, f"❌ factor准确率异常: {acc_fac}"

    print("   ✅ 历史表现跟踪正常")


def test_performance_based_weights():
    """测试基于表现调整权重"""
    print("\n" + "=" * 60)
    print("📊 测试 2: 基于表现权重调整")
    print("=" * 60)

    model = FusionModel()

    # 给 sequence 灌入优秀表现，factor 灌入差表现
    for i in range(30):
        model.update_performance('sequence', correct=True, confidence=0.8)
        model.update_performance('factor', correct=False, confidence=0.6)
        model.update_performance('sentiment', correct=True, confidence=0.7)
        model.update_performance('transformer', correct=(i % 2 == 0), confidence=0.5)

    offsets = model._calc_performance_weights()
    print(f"   权重偏移: {offsets}")

    # sequence 表现好 → 正偏移
    assert offsets.get('sequence', 0) > 0, f"❌ sequence偏移应正: {offsets.get('sequence')}"
    # factor 表现差 → 负偏移
    assert offsets.get('factor', 0) < 0, f"❌ factor偏移应负: {offsets.get('factor')}"

    print("   ✅ 表现权重偏移合理")


def test_full_weight_adjustment():
    """测试完整权重调整流程"""
    print("\n" + "=" * 60)
    print("📊 测试 3: 完整权重调整")
    print("=" * 60)

    model = FusionModel()

    # 无历史数据时
    weights1 = model.adjust_weights_dynamically('sideways')
    w_sum = sum(weights1.values())
    print(f"   无历史·震荡市: {weights1}")
    assert abs(w_sum - 1.0) < 0.01, f"❌ 权重和不为1: {w_sum}"

    # 有历史数据时（sequence 表现好）
    for i in range(30):
        model.update_performance('sequence', correct=True, confidence=0.8)
        model.update_performance('factor', correct=(i % 3 != 0), confidence=0.6)
        model.update_performance('sentiment', correct=(i % 2 == 0), confidence=0.5)
        model.update_performance('transformer', correct=True, confidence=0.7)

    weights2 = model.adjust_weights_dynamically('bull',
                                                confidence_scores={
                                                    'sequence': 0.8, 'factor': 0.7,
                                                    'sentiment': 0.5, 'transformer': 0.7
                                                },
                                                volume_trend='surge',
                                                sentiment_strength='strong')

    w_sum2 = sum(weights2.values())
    print(f"   有历史·牛市·放量: {weights2}")
    assert abs(w_sum2 - 1.0) < 0.01, f"❌ 权重和不为1: {w_sum2}"
    assert weights2['sequence'] >= 0.08, "❌ sequence权重过低"
    assert abs(weights2['sequence'] - weights2['factor']) < 0.3, \
        "❌ 权重差异过大，可能有问题"

    print("   ✅ 完整权重调整通过")


def test_weight_stability():
    """测试权重的稳定性（相似结果不应大幅跳变）"""
    print("\n" + "=" * 60)
    print("📊 测试 4: 权重稳定性")
    print("=" * 60)

    model = FusionModel()

    # 稳定表现
    for i in range(30):
        for t in ['sequence', 'factor', 'sentiment', 'transformer']:
            model.update_performance(t, correct=(i % 2 == 0), confidence=0.6)

    w1 = model.adjust_weights_dynamically('sideways')
    w2 = model.adjust_weights_dynamically('sideways')  # 第二次调用应相同

    for key in w1:
        diff = abs(w1[key] - w2[key])
        assert diff < 0.01, f"❌ {key} 不稳定: {w1[key]:.4f} → {w2[key]:.4f}"

    print(f"   W1: {w1}")
    print(f"   W2: {w2}")
    print("   ✅ 权重稳定（两次调用结果一致）")


if __name__ == '__main__':
    test_performance_tracking()
    test_performance_based_weights()
    test_full_weight_adjustment()
    test_weight_stability()

    print("\n" + "=" * 60)
    print("🎉 P1-3 动态融合权重全部通过!")
    print("=" * 60)
