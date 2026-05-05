#!/usr/bin/env python3
"""
全量模型重训 — P0/P1/P2 改进后模型重建

用新的 DataPipeline (37维技术指标 + 6维市场上下文 = 43维)
训练新的 SequenceTower (feature_size=35, 裁剪至35维)
保留旧模型的输出层知识做迁移学习种子

用法:
  python3 src/retrain_all.py                    # 全量重训
  python3 src/retrain_all.py --symbols 600519   # 指定重训
  python3 src/retrain_all.py --quick            # 只训20epoch快速验证
"""

import sys, os, time, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from typing import List, Optional
import argparse

from src.sequence_tower import SequenceTower, TORCH_AVAILABLE, get_best_device
from core.data_pipeline import DataPipeline


def get_model_list() -> List[dict]:
    """获取需要重训的模型清单"""
    model_dir = Path(__file__).parent.parent / 'models'
    models = []
    for f in sorted(model_dir.glob('*_sequence.pth')):
        name = f.stem.replace('_sequence', '')
        # 解析代码和交易所
        parts = name.split('_')
        if len(parts) >= 2:
            code = parts[0]
            exchange = parts[1]
        else:
            code = name
            exchange = 'SZ' if code.startswith(('0', '3', '2')) else 'SH'
        models.append({
            'path': str(f),
            'code': code,
            'exchange': exchange,
            'symbol': f'{code}.{exchange}',
            'name': f'{code}.{exchange}',
        })
    return models


def migrate_knowledge(old_path: str, new_tower: SequenceTower) -> bool:
    """
    从旧模型迁移知识到新模型

    旧模型(15维) → 新模型(35维)
    LSTM 层维度变大了，不能直接迁移
    但 FC 输出层可以复用
    """
    try:
        ckpt = torch.load(old_path, map_location='cpu', weights_only=False)
        old_fs = ckpt.get('feature_size', 15)
        old_fh = ckpt.get('forecast_horizon', 5)

        old_state = ckpt['model_state_dict']
        new_state = new_tower.model.state_dict()

        # 只迁移维度兼容的层
        # fc2 (输出层) 维度: [forecast_horizon, hidden_size] — 兼容
        # fc1 维度: [hidden_size, hidden_size*2] — 如果 hidden_size 一致则可迁移
        mapped = 0
        for k in old_state:
            if k in new_state and old_state[k].shape == new_state[k].shape:
                new_state[k] = old_state[k].clone()
                mapped += 1

        if mapped > 0:
            new_tower.model.load_state_dict(new_state, strict=False)
            print(f"  ↪ 迁移 {mapped}/{len(new_state)} 层参数")
            return True
        else:
            print(f"  ↪ 无兼容层可迁移")
            return False
    except Exception as e:
        print(f"  ↪ 迁移失败: {e}")
        return False


def retrain_single(symbol: str, epochs: int = 80, batch_size: int = 32,
                   lr: float = 0.002, quick: bool = False) -> dict:
    """
    重训单只股票模型

    Args:
        symbol: 股票代码 (如 600519.SH)
        epochs: 训练轮数
        quick: 快速模式（少epoch）
    """
    from core.data_pipeline import DataPipeline

    pipe = DataPipeline()
    model_dir = Path(__file__).parent.parent / 'models'

    # 加载数据
    df = pipe.full_pipeline(symbol, days=500, add_context=True)
    if df is None or len(df) < 100:
        return {'symbol': symbol, 'status': 'failed', 'reason': '数据不足'}

    # 检查是否有旧模型可迁移
    code = symbol.split('.')[0]
    exchange = symbol.split('.')[1] if '.' in symbol else 'SH'
    old_paths = [
        model_dir / f'{code}_{exchange}_sequence.pth',
    ]

    # 创建新模型
    tower = SequenceTower(
        sequence_length=60,
        forecast_horizon=5,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
        feature_size=35
    )

    # 预构建模型
    tower.model = tower.build_model(tower.feature_size)

    # 尝试迁移知识
    old_found = old_paths[0]
    if old_found.exists():
        old_fs = 15  # 旧模型都是15维
        migrate_knowledge(str(old_found), tower)

    # 训练
    actual_epochs = 20 if quick else epochs
    tower.train(df, epochs=actual_epochs, batch_size=batch_size, learning_rate=lr)

    # 验证预测是否正常
    try:
        pred, conf = tower.predict(df)
        if np.isnan(pred).any():
            return {'symbol': symbol, 'status': 'failed', 'reason': '预测NaN'}
    except Exception as e:
        return {'symbol': symbol, 'status': 'failed', 'reason': str(e)}

    # 保存
    save_path = model_dir / f'{code}_{exchange}_sequence.pth'
    tower.save(str(save_path))

    return {
        'symbol': symbol,
        'status': 'success',
        'samples': len(df),
        'confidence': float(conf),
        'predicted': [float(f"{p:.2f}") for p in pred],
    }


def retrain_batch(symbols: List[str], epochs: int = 80, quick: bool = False,
                  max_parallel: int = 1):
    """批量重训"""
    total = len(symbols)
    results = {'success': 0, 'failed': 0, 'skipped': 0, 'details': []}

    print(f"\n{'='*60}")
    print(f"🔨 全量模型重训 (P0/P1/P2 升级版)")
    print(f"  数据集: {total} 只股票")
    print(f"  设备: {get_best_device()}")
    print(f"  特征维度: 35 (含市场上下文)")
    print(f"  Epochs: {'20 (快速)' if quick else str(epochs)}")
    print(f"{'='*60}\n")

    for idx, symbol in enumerate(symbols):
        print(f"\n[{idx+1}/{total}] {symbol}...")
        start_t = time.time()

        result = retrain_single(symbol, epochs=epochs, quick=quick)

        elapsed = time.time() - start_t
        if result['status'] == 'success':
            results['success'] += 1
            print(f"  ✅ 完成 ({elapsed:.0f}s) | 样本:{result['samples']} "
                  f"置信度:{result['confidence']:.2f}")
        elif result.get('reason') == '数据不足':
            results['skipped'] += 1
            print(f"  ⏭ 跳过 (数据不足, {elapsed:.0f}s)")
        else:
            results['failed'] += 1
            print(f"  ❌ 失败 ({result.get('reason', '')}, {elapsed:.0f}s)")

        results['details'].append(result)

    print(f"\n{'='*60}")
    print(f"🏁 重训完成")
    print(f"  成功: {results['success']}, 跳过: {results['skipped']}, 失败: {results['failed']}")
    print(f"{'='*60}")

    return results


def quick_verify():
    """快速验证 — 只训3只看效果"""
    symbols = ['600519.SH', '300750.SZ', '002475.SZ']
    print(f"快速验证: {symbols}")
    return retrain_batch(symbols, epochs=40, quick=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='全量模型重训')
    parser.add_argument('--symbols', nargs='+', help='指定重训的股票代码')
    parser.add_argument('--quick', action='store_true', help='快速模式(20epoch)')
    parser.add_argument('--epochs', type=int, default=80, help='训练轮数')
    parser.add_argument('--verify', action='store_true', help='只验证3只')
    args = parser.parse_args()

    if args.verify:
        quick_verify()
    elif args.symbols:
        retrain_batch(args.symbols, epochs=args.epochs, quick=args.quick)
    else:
        models = get_model_list()
        symbols = [m['symbol'] for m in models]
        print(f"找到 {len(symbols)} 个待重训模型")
        retrain_batch(symbols, epochs=args.epochs, quick=args.quick)
