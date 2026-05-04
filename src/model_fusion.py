#!/usr/bin/env python3
"""
Phase 9.1: 模型融合优化
- 多模型加权融合
- 动态权重调整
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import pandas as pd
import urllib.request
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("📊 Phase 9.1: 模型融合优化")
print("="*70)

def get_klines(code, days=300):
    try:
        url = f"https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData?symbol={code}&scale=240&datalen={days}"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode('utf-8'))
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['day'])
        for col in ['close', 'high', 'low', 'open']:
            df[col] = df[col].astype(float)
        df['volume'] = df['volume'].astype(int)
        return df.sort_values('date').reset_index(drop=True)
    except:
        return None

def prepare_features(df):
    df = df.copy()
    df['returns'] = df['close'].pct_change()
    for p in [5, 10, 20]:
        df[f'ma{p}'] = df['close'].rolling(p).mean()
        df[f'bias{p}'] = (df['close'] - df[f'ma{p}']) / df[f'ma{p}']
    
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, 0.01)
    df['rsi'] = 100 - 100 / (1 + rs)
    
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    df['volatility'] = df['returns'].rolling(20).std()
    df['vol_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
    
    return df

def train_fusion_model(df):
    """训练融合模型"""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    
    df = prepare_features(df)
    df = df.dropna()
    
    feature_cols = [c for c in df.columns if c.startswith(('ma', 'bias', 'rsi', 'macd', 'vol'))]
    df['label'] = (df['close'].shift(-5) > df['close']).astype(int)
    
    X = df[feature_cols].values[:-5]
    y = df['label'].values[:-5]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # 训练多个模型
    models = {}
    accuracies = {}
    
    # XGBoost
    gb = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
    gb.fit(X_train, y_train)
    gb_pred = gb.predict(X_test)
    gb_prob = gb.predict_proba(X_test)[:, 1]
    models['xgboost'] = gb
    accuracies['xgboost'] = accuracy_score(y_test, gb_pred)
    
    # RandomForest
    rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_prob = rf.predict_proba(X_test)[:, 1]
    models['rf'] = rf
    accuracies['rf'] = accuracy_score(y_test, rf_pred)
    
    # LogisticRegression
    lr = LogisticRegression(max_iter=500)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_prob = lr.predict_proba(X_test)[:, 1]
    models['lr'] = lr
    accuracies['lr'] = accuracy_score(y_test, lr_pred)
    
    # 融合预测
    # 动态权重：根据准确率分配
    total_acc = sum(accuracies.values())
    weights = {k: v / total_acc for k, v in accuracies.items()}
    
    fusion_prob = (
        gb_prob * weights['xgboost'] +
        rf_prob * weights['rf'] +
        lr_prob * weights['lr']
    )
    fusion_pred = (fusion_prob >= 0.5).astype(int)
    fusion_acc = accuracy_score(y_test, fusion_pred)
    
    return {
        'models': models,
        'weights': weights,
        'accuracies': accuracies,
        'fusion_accuracy': fusion_acc,
        'feature_cols': feature_cols,
    }

# 主程序
test_stocks = [
    ('sz301308', '江波龙'),
    ('sh600519', '贵州茅台'),
    ('sz002475', '立讯精密'),
    ('sh600036', '招商银行'),
    ('sh600276', '恒瑞医药'),
]

print("\n📊 训练融合模型")
print("="*70)

all_results = []

for code, name in test_stocks:
    print(f"\n🔍 {name} ({code})...")
    df = get_klines(code, 300)
    
    if df is None or len(df) < 150:
        print("   ⚠️ 数据不足")
        continue
    
    result = train_fusion_model(df)
    
    print(f"   XGBoost: {result['accuracies']['xgboost']:.1%}")
    print(f"   RF: {result['accuracies']['rf']:.1%}")
    print(f"   LR: {result['accuracies']['lr']:.1%}")
    print(f"   融合: {result['fusion_accuracy']:.1%}")
    print(f"   权重: XGB={result['weights']['xgboost']:.2f}, RF={result['weights']['rf']:.2f}, LR={result['weights']['lr']:.2f}")
    
    all_results.append({
        'code': code,
        'name': name,
        'fusion_accuracy': result['fusion_accuracy'],
        'weights': result['weights'],
    })

# 保存
with open('model_fusion_results.json', 'w') as f:
    json.dump({
        'update_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'results': all_results,
    }, f, ensure_ascii=False, indent=2)

print("\n" + "="*70)
if all_results:
    avg_fusion = np.mean([r['fusion_accuracy'] for r in all_results])
    print(f"✅ 平均融合准确率: {avg_fusion:.1%}")
print("📁 已保存: model_fusion_results.json")
print("="*70)
