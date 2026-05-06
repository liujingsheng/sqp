#!/usr/bin/env python3
"""测试原始 fusion_model 预测"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.fusion_model import FusionModel
from src.sequence_tower import SequenceTower
from src.factor_tower import FactorTower
from src.transformer_tower import TransformerTower
from data_loader import DataLoader

TEST_STOCKS = ["SZ301308", "SZ002371", "SH603501", "SZ300750", "SZ002475"]

fusion = FusionModel()
seq_tower = SequenceTower()
factor_tower = FactorTower()
transformer = TransformerTower()
loader = DataLoader()

print("=" * 60)
print("Fusion Model 原始测试 (无增强/无过滤)")
print("=" * 60)

for symbol in TEST_STOCKS:
    try:
        df = loader.load_price_data(symbol, days=360)
        if len(df) < 200:
            continue
        
        # 加载模型
        import torch
        model_path = f"models/{symbol.split('SZ')[1] if 'SZ' in symbol else symbol.split('SH')[1]}_{symbol[:2].upper()}_sequence.pth"
        if Path(model_path).exists():
            seq_tower.load(model_path)
        
        # 预测
        result = fusion.predict(
            sequence_tower=seq_tower,
            factor_tower=factor_tower,
            sentiment_tower=None,
            transformer_tower=transformer,
            price_df=df,
            news_list=[]
        )
        
        print(f"{symbol}: {result.signal} ({result.confidence:.1%})")
        
    except Exception as e:
        print(f"{symbol}: ❌ {e}")
