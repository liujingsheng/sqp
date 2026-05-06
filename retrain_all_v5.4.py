#!/usr/bin/env python3
"""
V5.4 批量重训脚本
- 训练轮数：120 (80→120, +50%)
- 早停耐心：20
- 自动备份旧模型
"""

import sys
import os
from pathlib import Path
import shutil
from datetime import datetime

# 添加路径
sys.path.insert(0, str(Path(__file__).parent))

from src.predictor import StockPredictor
from src.data_loader import DataLoader
from core.trainer import train_single, TRAINING_STATUS
import json

# 配置
MODELS_DIR = Path(__file__).parent / 'models'
BACKUP_DIR = Path(__file__).parent / 'models_backup'
STOCK_POOL_FILE = Path(__file__).parent / 'stock_pool.json'

# V5.4 训练配置
V5_4_CONFIG = {
    'epochs': 120,
    'early_stop_patience': 20,
}

def load_stock_pool():
    """加载股票池"""
    if not STOCK_POOL_FILE.exists():
        print(f"❌ 股票池文件不存在：{STOCK_POOL_FILE}")
        return []
    
    with open(STOCK_POOL_FILE) as f:
        data = json.load(f)
    
    return data.get('watchlist', [])


def backup_models():
    """备份旧模型"""
    if not MODELS_DIR.exists():
        print("⚠️  模型目录不存在，跳过备份")
        return
    
    # 创建备份目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_path = BACKUP_DIR / f'v5.3_backup_{timestamp}'
    
    print(f"📦 备份旧模型到：{backup_path}")
    shutil.copytree(MODELS_DIR, backup_path)
    print(f"✅ 备份完成")
    
    return backup_path


def retrain_all():
    """批量重训所有股票"""
    print('=' * 70)
    print('🚀 V5.4 批量重训')
    print('=' * 70)
    print()
    print(f'训练配置:')
    print(f'  轮数：{V5_4_CONFIG["epochs"]} (80→120, +50%)')
    print(f'  早停：{V5_4_CONFIG["early_stop_patience"]}')
    print()
    
    # 加载股票池
    stocks = load_stock_pool()
    if not stocks:
        print("❌ 股票池为空")
        return
    
    print(f'股票池：{len(stocks)} 只')
    print()
    
    # 备份旧模型
    backup_path = backup_models()
    print()
    
    # 重训统计
    total = len(stocks)
    success = 0
    failed = 0
    skipped = 0
    
    # 开始训练
    print('=' * 70)
    print('开始训练...')
    print('=' * 70)
    print()
    
    for i, stock in enumerate(stocks, 1):
        symbol = stock.get('symbol', '')
        name = stock.get('name', '')
        
        print(f'[{i}/{total}] {name} ({symbol})')
        
        # 检查是否已有模型
        code = symbol.replace('.SH', '_SH').replace('.SZ', '_SZ').replace('.', '_')
        model_file = MODELS_DIR / f'{code}_sequence.pth'
        
        if model_file.exists():
            # 已有模型，可以选择跳过或覆盖
            # V5.4: 覆盖重训
            print(f'  📝 已有模型，V5.4 覆盖重训...')
        
        # 训练
        try:
            result = train_single(symbol, name)
            
            if result.get('success'):
                success += 1
                status = '✅'
                elapsed = result.get('elapsed', 0)
                print(f'  {status} 完成 ({elapsed:.0f}s)')
            elif result.get('message') == '已有模型':
                skipped += 1
                status = '⏭️'
                print(f'  {status} 跳过 (已有模型)')
            else:
                failed += 1
                status = '❌'
                print(f'  {status} 失败：{result.get("message", "未知")}')
        
        except Exception as e:
            failed += 1
            print(f'  ❌ 异常：{str(e)[:50]}')
        
        print()
    
    # 汇总
    print('=' * 70)
    print('📊 训练完成')
    print('=' * 70)
    print()
    print(f'总计：{total} 只')
    print(f'✅ 成功：{success}')
    print(f'❌ 失败：{failed}')
    print(f'⏭️  跳过：{skipped}')
    print()
    
    if backup_path:
        print(f'备份位置：{backup_path}')
        print(f'如需恢复：cp -r {backup_path}/* models/')
    
    print()
    print('=' * 70)
    print('✅ V5.4 批量重训完成')
    print('=' * 70)


if __name__ == '__main__':
    retrain_all()
