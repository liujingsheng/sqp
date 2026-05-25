#!/usr/bin/env python3
"""
P4 改进验证脚本
验证所有核心模块: SequenceTower回归, Transformer回归, GatedFusion, 基本面, 截面特征
"""
import sys, os, warnings, time
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

import numpy as np
import pandas as pd
from pathlib import Path


def test_sequence_tower_regression():
    """验证 SequenceTower 回归模式训练+预测"""
    print('\n' + '='*60)
    print('TEST 1: SequenceTower 回归模式')
    print('='*60)

    from sequence_tower import SequenceTower
    from data_loader import DataLoader

    loader = DataLoader(cache_dir='data')
    df = loader.load_price_data('600519.SH', days=730)

    if df is None or len(df) < 200:
        print('SKIP: 数据不足')
        return False

    # 回归模式
    seq = SequenceTower(
        sequence_length=60, forecast_horizon=5,
        hidden_size=32, num_layers=1, dropout=0.5,
        feature_size=35, use_regression=True
    )

    t0 = time.time()
    seq.train(df, epochs=10, batch_size=32, learning_rate=0.0005)
    train_time = time.time() - t0
    print(f'  训练耗时: {train_time:.1f}s')
    print(f'  训练模式: {"回归(Huber)" if seq._use_regression else "分类(BCE)"}')
    print(f'  是否已训练: {seq.is_trained}')
    print(f'  训练损失记录: {len(seq._train_loss_history)} epochs')

    # 预测
    pred_prices, confidence = seq.predict(df)
    current = df['close'].values[-1]
    pred_ret = (pred_prices[-1] - current) / current
    print(f'  当前价: {current:.2f}, 预测价: {pred_prices[-1]:.2f}')
    print(f'  预期收益: {pred_ret:+.2%}, 置信度: {confidence:.3f}')

    # 规则预测融合
    rule_prices, rule_conf, rule_ret = seq._rule_based_predict(df)
    print(f'  规则预测收益: {rule_ret:+.2%} (conf={rule_conf:.3f})')

    assert seq.is_trained, '模型未标记为已训练'
    assert confidence > 0.3, f'置信度过低: {confidence}'
    print('✅ SequenceTower 回归模式通过')
    return True


def test_transformer_regression():
    """验证 Transformer 回归模式"""
    print('\n' + '='*60)
    print('TEST 2: TransformerTower 回归模式')
    print('='*60)

    from transformer_tower_pytorch import TransformerTowerPyTorch
    from data_loader import DataLoader

    loader = DataLoader(cache_dir='data')
    df = loader.load_price_data('600519.SH', days=730)

    if df is None or len(df) < 200:
        print('SKIP: 数据不足')
        return False

    trans = TransformerTowerPyTorch(
        d_model=64, num_heads=4, num_layers=3,
        d_ff=256, dropout=0.1,
        sequence_length=60, forecast_horizon=5,
        feature_size=45, use_regression=True
    )

    t0 = time.time()
    result = trans.train_model(df, epochs=10, batch_size=32, learning_rate=0.001)
    train_time = time.time() - t0
    print(f'  训练耗时: {train_time:.1f}s')
    print(f'  训练模式: {"回归(Huber)" if trans._use_regression else "分类(BCE)"}')
    print(f'  训练结果: {result.get("status")}, final_loss={result.get("final_loss", 0):.6f}')

    # 预测
    signal, confidence, pred_return = trans.predict(df)
    print(f'  Signal: {signal:+.2f}, Confidence: {confidence:.3f}, Pred Return: {pred_return:+.4f}')

    assert trans.is_trained, '模型未标记为已训练'
    assert 0.2 <= confidence <= 0.9, f'置信度异常: {confidence}'
    print('✅ Transformer 回归模式通过')
    return True


def test_gated_fusion():
    """验证 GatedFusion 模块"""
    print('\n' + '='*60)
    print('TEST 3: GatedFusion')
    print('='*60)

    from fusion_model import FusionModel, GatedFusion

    # 测试创建
    fm = FusionModel(verbose=False, use_gated_fusion=True)
    print(f'  GatedFusion 已创建: {fm.gated_fusion is not None}')

    # 测试启发式门控
    signals = {'sequence': 0.3, 'factor': -0.1, 'sentiment': 0.05, 'transformer': 0.2}
    confs = {'sequence': 0.6, 'factor': 0.5, 'sentiment': 0.4, 'transformer': 0.55}

    if fm.gated_fusion is not None:
        gates = fm.gated_fusion.predict_gates(signals, confs, 'sideways')
        print(f'  门控权重: {", ".join(f"{k}={v:.3f}" for k, v in gates.items())}')
        total = sum(gates.values())
        assert abs(total - 1.0) < 0.05, f'权重和≠1: {total}'
        print(f'  权重和: {total:.4f}')

    # 测试动态权重调整
    weights = fm.adjust_weights_dynamically('sideways', confs)
    print(f'  动态权重: {", ".join(f"{k}={v:.3f}" for k, v in weights.items())}')
    print('✅ GatedFusion 通过')
    return True


def test_fundamental_loader():
    """验证基本面加载器"""
    print('\n' + '='*60)
    print('TEST 4: FundamentalLoader')
    print('='*60)

    from fundamental_loader import FundamentalLoader

    fl = FundamentalLoader()
    factors = fl.get_fundamental_factors('600519.SH')
    print(f'  基本面因子: PE={factors.get("pe_ttm",0):.1f}, ROE={factors.get("roe",0):.1%}')
    print(f'  营收增速: {factors.get("revenue_growth_yoy",0):.1%}, 利润增速: {factors.get("profit_growth_yoy",0):.1%}')

    scores = fl.score_fundamentals(factors)
    print(f'  综合得分: {scores.get("composite",0):.3f}')
    print('✅ FundamentalLoader 通过')
    return True


def test_cross_sectional():
    """验证截面特征"""
    print('\n' + '='*60)
    print('TEST 5: CrossSectionalFeatures')
    print('='*60)

    from cross_sectional import CrossSectionalFeatures
    from data_loader import DataLoader
    from fundamental_loader import FundamentalLoader

    loader = DataLoader(cache_dir='data')
    df = loader.load_price_data('600519.SH', days=365)

    if df is None:
        print('SKIP: 数据不足')
        return False

    fl = FundamentalLoader()
    factors = fl.get_fundamental_factors('600519.SH')
    fund_scores = fl.score_fundamentals(factors)

    cs = CrossSectionalFeatures()
    features = cs.compute_features('600519.SH', df, fund_scores)

    print(f'  截面特征:')
    for k, v in features.items():
        print(f'    {k}: {v:.4f}' if isinstance(v, float) else f'    {k}: {v}')
    print('✅ CrossSectionalFeatures 通过')
    return True


def test_position_sizer():
    """验证仓位管理"""
    print('\n' + '='*60)
    print('TEST 6: PositionSizer')
    print('='*60)

    from position_sizer import PositionSizer, PositionConfig
    from data_loader import DataLoader

    loader = DataLoader(cache_dir='data')
    df = loader.load_price_data('600519.SH', days=365)

    if df is None:
        print('SKIP: 数据不足')
        return False

    config = PositionConfig(max_position=0.5, kelly_fraction=0.5)
    sizer = PositionSizer(config)

    pos_pct, stop_loss = sizer.calculate_position(
        'BUY', confidence=0.65,
        current_price=df['close'].values[-1],
        capital=100000, price_df=df, win_rate=0.55
    )
    print(f'  目标仓位: {pos_pct:.1%}')
    print(f'  止损价: {stop_loss:.2f}')
    assert 0 <= pos_pct <= config.max_position, f'仓位超出范围: {pos_pct}'

    # 多级止损
    stops = sizer.get_stop_loss(df['close'].values[-1], df)
    print(f'  止损: hard={stops["hard_stop"]:.2f}, ATR={stops["atr_stop"]:.2f}, trailing={stops["trailing_stop"]:.2f}')

    # 连续亏损测试
    sizer.record_trade(100, 95, 100)  # 亏损
    sizer.record_trade(100, 93, 100)  # 亏损
    pos_pct2, _ = sizer.calculate_position('BUY', 0.65, df['close'].values[-1], 100000, df)
    print(f'  连续亏损后仓位: {pos_pct2:.1%} (应该减半)')

    print('✅ PositionSizer 通过')
    return True


def test_walk_forward():
    """验证 Walk-Forward 回测"""
    print('\n' + '='*60)
    print('TEST 7: WalkForwardBacktest')
    print('='*60)

    from walk_forward_backtest import WalkForwardBacktest
    from data_loader import DataLoader

    loader = DataLoader(cache_dir='data')
    df = loader.load_price_data('600519.SH', days=500)

    if df is None or len(df) < 200:
        print('SKIP: 数据不足')
        return False

    wf = WalkForwardBacktest(capital=100000, n_splits=3, train_window=200, test_window=60)

    splits = wf.generate_splits(len(df))
    print(f'  Walk-Forward 切分: {len(splits)}个')
    for i, (te, ts, ted) in enumerate(splits[:3]):
        print(f'    Split {i}: train_end={te}, test_start={ts}, test_end={ted}')

    # 简单预测函数
    def simple_predictor(hist_df):
        close = hist_df['close'].values
        last_px = close[-1] if len(close) > 0 else 0
        ma5 = np.mean(close[-5:]) if len(close) >= 5 else last_px
        ma20 = np.mean(close[-20:]) if len(close) >= 20 else last_px
        if ma5 > ma20:
            return {'signal': 'BUY', 'confidence': 0.55}
        return {'signal': 'HOLD', 'confidence': 0.4}

    result = wf.run('600519.SH', df, simple_predictor, n_splits=2)
    print(f'  Walk-Forward 结果:')
    print(f'    平均收益: {result["avg_return"]:+.2%}')
    print(f'    胜率: {result["win_rate"]:.0%}')
    print(f'    交易次数: {result["total_trades"]}')
    print(f'    p-value: {result["p_value"]:.3f} ({"显著" if result["significant"] else "不显著"})')

    print('✅ WalkForwardBacktest 通过')
    return True


def main():
    print('='*60)
    print('🦐 SQP P4 改进验证')
    print('='*60)
    print(f'Python: {sys.version}')

    tests = [
        ('SequenceTower回归', test_sequence_tower_regression),
        ('Transformer回归', test_transformer_regression),
        ('GatedFusion', test_gated_fusion),
        ('FundamentalLoader', test_fundamental_loader),
        ('CrossSectionalFeatures', test_cross_sectional),
        ('PositionSizer', test_position_sizer),
        ('WalkForwardBacktest', test_walk_forward),
    ]

    results = {}
    for name, test_fn in tests:
        try:
            passed = test_fn()
            results[name] = 'PASS' if passed else 'FAIL'
        except Exception as e:
            import traceback
            print(f'\n❌ {name} CRASHED: {e}')
            traceback.print_exc()
            results[name] = 'ERROR'

    print('\n' + '='*60)
    print('验证结果汇总')
    print('='*60)
    for name, status in results.items():
        icon = '✅' if status == 'PASS' else '❌' if status == 'FAIL' else '💥'
        print(f'  {icon} {name}: {status}')

    passed = sum(1 for v in results.values() if v == 'PASS')
    total = len(results)
    print(f'\n{passed}/{total} 通过')

    return passed == total


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
