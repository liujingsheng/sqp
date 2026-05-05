#!/usr/bin/env python3
"""
全量模型批量微调 — 一次跑完所有136只股票
用 DMA (Direct Memory Access) 模式节省内存，避免 OOM
"""

import sys, os, time, gc, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
warnings.filterwarnings('ignore')

import numpy as np
import torch
from pathlib import Path
from datetime import datetime

MODEL_DIR = Path(__file__).parent.parent / 'models'
BATCH_SIZE = 10  # 每轮加载 BATCH_SIZE 个模型，逐个训练

def load_all_models() -> list:
    """扫描所有模型文件"""
    models = []
    for f in sorted(MODEL_DIR.glob('*_sequence.pth')):
        name = f.stem.replace('_sequence', '').replace('_', '.')
        if '.' not in name:
            continue
        models.append({'symbol': name, 'path': str(f)})
    return models

def batch_finetune(models: list, epochs: int = 8, lr: float = 0.0003):
    """批量微调"""
    total = len(models)
    done, failed = 0, 0

    print(f"{'='*60}")
    print(f"🔨 全量模型批量微调")
    print(f"  模型数: {total}")
    print(f"  Epochs: {epochs}, 学习率: {lr}")
    print(f"  设备: {torch.device('mps' if torch.backends.mps.is_available() else 'cpu')}")
    print(f"{'='*60}")

    from core.data_pipeline import DataPipeline
    from src.sequence_tower import SequenceTower

    pipe = DataPipeline()
    start_time = time.time()

    for idx, m in enumerate(models):
        t0 = time.time()
        try:
            # 加载数据（用最近 350 天）
            df = pipe.full_pipeline(m['symbol'], days=380, add_context=True)
            if df is None or len(df) < 60:
                failed += 1
                if (idx+1) % 10 == 0:
                    print(f"  [{idx+1}/{total}] {m['symbol']}: 数据不足 ⏭")
                continue

            # 只保留最后 80 天微调
            recent = df.iloc[-85:].reset_index(drop=True)

            # 加载模型
            tower = SequenceTower(feature_size=35)
            loaded = tower.load(m['path'])
            if not loaded or tower.model is None:
                failed += 1
                continue

            # 微调
            tower.finetune(recent, epochs=epochs, lr=lr)
            tower.save(m['path'])

            # 释放内存
            del tower, df, recent
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

            done += 1
            elapsed = time.time() - t0

            if (idx+1) % 10 == 0:
                print(f"  [{idx+1}/{total}] {m['symbol']}: ✅ ({elapsed:.1f}s) 进度{((idx+1)/total*100):.0f}%")

        except Exception as e:
            failed += 1
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            if (idx+1) % 10 == 0:
                print(f"  [{idx+1}/{total}] {m['symbol']}: ❌ {str(e)[:40]}")

        # 每轮清理 + 休息
        if (idx+1) % BATCH_SIZE == 0:
            time.sleep(1)

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"🏁 全量微调完成! {done}/{total} 成功, {failed}/{total} 失败")
    print(f"  总耗时: {total_time/60:.1f} 分钟")
    print(f"{'='*60}")


if __name__ == '__main__':
    models = load_all_models()
    print(f"扫描到 {len(models)} 个模型")
    batch_finetune(models, epochs=8, lr=0.0003)
