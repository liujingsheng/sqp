"""
定时任务调度器
- 每日 02:00 模型重训（每次5只，逐步消化）
- 每日 20:00 自动训练（增量）
- 数据清理
"""

import schedule
import time
import os
import sys
import json
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

BATCH_SIZE = 5  # 每次重训5只


def retrain_batch():
    """批量重训 — 每次5只，用 retrain_all.py"""
    print(f"[{datetime.now()}] 开始批量重训 ({BATCH_SIZE}只)...")

    # 获取重训进度
    state_file = Path(__file__).parent / 'data' / 'retrain_state.json'
    state = {'progress': 0, 'done': False, 'last_symbol': ''}
    if state_file.exists():
        try:
            with open(state_file) as f:
                state = json.load(f)
        except:
            pass

    if state.get('done'):
        print("  全量重训已完成，跳过")
        return

    from src.retrain_all import get_model_list, retrain_single

    models = get_model_list()
    progress = state.get('progress', 0)

    if progress >= len(models):
        state['done'] = True
        state['progress'] = len(models)
        with open(state_file, 'w') as f:
            json.dump(state, f)
        print("  ✅ 全量重训完成!")
        return

    batch = models[progress:progress + BATCH_SIZE]
    print(f"  [{progress}/{len(models)}] 重训 {len(batch)} 只...")

    done = 0
    failed = 0
    for m in batch:
        try:
            print(f"    {m['symbol']}...", end='', flush=True)
            r = retrain_single(m['symbol'], epochs=60)
            if r['status'] == 'success':
                print(" ✅")
                done += 1
            else:
                print(f" ⏭ ({r.get('reason', '')})")
                failed += 1
        except Exception as e:
            print(f" ❌ {e}")
            failed += 1

    state['progress'] = progress + len(batch)
    state['last_symbol'] = batch[-1]['symbol']
    state['done'] = (state['progress'] >= len(models))
    with open(state_file, 'w') as f:
        json.dump(state, f)

    print(f"  本轮: {done}成功, {failed}失败 | 总进度: {state['progress']}/{len(models)}")


def daily_finetune():
    """每日增量微调 — 用最新数据更新所有模型"""
    print(f"[{datetime.now()}] 开始每日增量微调...")

    sys.path.insert(0, str(Path(__file__).parent))
    from core.data_pipeline import DataPipeline
    from src.sequence_tower import SequenceTower
    from src.retrain_all import get_model_list
    import warnings
    warnings.filterwarnings('ignore')

    models = get_model_list()
    print(f"  待微调: {len(models)} 只股票")

    done = 0
    failed = 0
    pipe = DataPipeline()

    for m in models:
        try:
            # 用最近300天数据微调
            df = pipe.full_pipeline(m['symbol'], days=350, add_context=True)
            if df is None or len(df) < 60:
                failed += 1
                continue

            tower = SequenceTower(feature_size=35)
            load_ok = tower.load(m['path'])
            if not load_ok:
                failed += 1
                continue

            # 只用最后60天（最新数据）微调
            recent = df.iloc[-80:].reset_index(drop=True)
            tower.finetune(recent, epochs=10, lr=0.0003)

            # 保存更新后的模型
            tower.save(m['path'])
            done += 1

            if (done + failed) % 10 == 0:
                print(f"  进度: {done}+{failed}/{len(models)}")

        except Exception as e:
            failed += 1
            continue

    print(f"  微调完成: {done}成功, {failed}失败/跳过")
    print(f"[{datetime.now()}] 完成")


def cleanup_old_data():
    """清理旧数据"""
    print(f"[{datetime.now()}] 开始清理旧数据...")
    cache_dir = Path(__file__).parent / 'data'
    removed = 0
    for f in cache_dir.glob('*_cache_*.json'):
        age = datetime.now() - datetime.fromtimestamp(f.stat().st_mtime)
        if age.days > 30:
            f.unlink()
            removed += 1
    print(f"  清理 {removed} 个过期缓存文件")
    print(f"[{datetime.now()}] 清理完成")


def health_check():
    """健康检查"""
    print(f"[{datetime.now()}] 健康检查...")
    # 检查模型目录
    model_dir = Path(__file__).parent / 'models'
    model_count = len(list(model_dir.glob('*.pth')))
    print(f"  模型数: {model_count}")
    print(f"[{datetime.now()}] 健康检查通过")


# 配置定时任务
schedule.every().day.at("02:00").do(retrain_batch)       # 每日2:00 全量重训
schedule.every().day.at("02:30").do(cleanup_old_data)     # 每日2:30 清理
schedule.every().day.at("20:00").do(daily_finetune)       # 每日20:00 微调
schedule.every(60).minutes.do(health_check)               # 每60分钟健康检查

if __name__ == '__main__':
    print("🤖 定时任务调度器 v3")
    print("任务列表:")
    print("  - 每日 02:00: 全量重训 (5只/次, 循环至全部完成)")
    print("  - 每日 02:30: 数据清理")
    print("  - 每日 20:00: 增量微调 (全部模型)")
    print("  - 每 60 分钟：健康检查")

    while True:
        schedule.run_pending()
        time.sleep(1)
