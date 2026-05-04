#!/usr/bin/env python3
"""
联芸科技 (sh688449) 量化预测模型训练
- 获取历史数据
- 计算技术指标
- 训练预测模型
- 保存模型文件
"""
import requests
import json
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

print("="*70)
print("🤖 联芸科技 (sh688449) 量化预测模型训练")
print("="*70)

# ============ Step 1: 获取历史数据 ============
print("\n📡 Step 1: 获取历史 K 线数据...")

def get_kline(code, days=200):
    """获取日 K 线数据"""
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={code},day,,,{days},qfq"
    try:
        resp = requests.get(url, timeout=10)
        data = resp.json()
        if 'data' in data and code in data['data']:
            kline = data['data'][code].get('qfq', [])
            return kline
    except Exception as e:
        print(f"   ❌ 获取失败：{e}")
    return None

kline = get_kline('sh688449', days=200)

if not kline or len(kline) < 60:
    print("   ❌ 数据不足，无法训练")
    exit(1)

print(f"   ✅ 获取 {len(kline)} 条 K 线数据")

# ============ Step 2: 构建 DataFrame ============
print("\n📊 Step 2: 数据处理...")

df = pd.DataFrame(kline, columns=['date', 'open', 'close', 'high', 'low', 'volume', 'turnover', 'amplitude'])
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

# 数值转换
for col in ['open', 'close', 'high', 'low', 'volume', 'turnover', 'amplitude']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna()

print(f"   ✅ 有效数据：{len(df)} 条")
print(f"   📅 时间范围：{df['date'].min().strftime('%Y-%m-%d')} ~ {df['date'].max().strftime('%Y-%m-%d')}")
print(f"   💰 最新收盘价：¥{df['close'].iloc[-1]:.2f}")

# ============ Step 3: 计算技术指标 ============
print("\n📈 Step 3: 计算技术指标...")

# MA 均线
df['ma5'] = df['close'].rolling(5).mean()
df['ma10'] = df['close'].rolling(10).mean()
df['ma20'] = df['close'].rolling(20).mean()
df['ma60'] = df['close'].rolling(60).mean()

# MACD
exp1 = df['close'].ewm(span=12, adjust=False).mean()
exp2 = df['close'].ewm(span=26, adjust=False).mean()
df['macd'] = exp1 - exp2
df['signal'] = df['macd'].ewm(span=9, adjust=False).mean()
df['macd_hist'] = df['macd'] - df['signal']

# RSI
delta = df['close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs = gain / loss
df['rsi'] = 100 - (100 / (1 + rs))

# 布林带
df['bb_mid'] = df['close'].rolling(20).mean()
df['bb_std'] = df['close'].rolling(20).std()
df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']

# 成交量均线
df['vol_ma5'] = df['volume'].rolling(5).mean()
df['vol_ma20'] = df['volume'].rolling(20).mean()

# 价格动量
df['momentum'] = df['close'].pct_change(10)
df['volatility'] = df['close'].pct_change().rolling(20).std()

# 标签：未来 5 天涨跌幅
df['label'] = (df['close'].shift(-5) - df['close']) / df['close']
df['label_bin'] = (df['label'] > 0.02).astype(int)  # 涨超 2% 为 1

df = df.dropna()

print(f"   ✅ 技术指标计算完成")
print(f"   📊 特征数量：{len(df.columns) - 2}")

# ============ Step 4: 准备训练数据 ============
print("\n🔧 Step 4: 准备训练数据...")

feature_cols = [
    'ma5', 'ma10', 'ma20', 'ma60',
    'macd', 'signal', 'macd_hist',
    'rsi',
    'bb_upper', 'bb_mid', 'bb_lower',
    'vol_ma5', 'vol_ma20',
    'momentum', 'volatility',
    'open', 'high', 'low', 'close', 'volume'
]

X = df[feature_cols].values
y = df['label_bin'].values

# 训练集/测试集划分 (80/20)
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"   训练集：{len(X_train)} 条")
print(f"   测试集：{len(X_test)} 条")

# ============ Step 5: 训练模型 ============
print("\n🤖 Step 5: 训练预测模型...")

try:
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    from sklearn.preprocessing import StandardScaler
    
    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 训练多个模型
    models = {
        'GradientBoosting': GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42),
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000)
    }
    
    results = []
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        results.append({
            'name': name,
            'model': model,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1
        })
        print(f"\n   {name}:")
        print(f"      准确率：{acc*100:.1f}%")
        print(f"      精确率：{prec*100:.1f}%")
        print(f"      召回率：{rec*100:.1f}%")
        print(f"      F1 分数：{f1*100:.1f}%")
    
    # 选择最佳模型
    best = max(results, key=lambda x: x['f1'])
    print(f"\n   🏆 最佳模型：{best['name']} (F1={best['f1']*100:.1f}%)")
    
except ImportError as e:
    print(f"   ❌ sklearn 未安装：{e}")
    print("   请运行：pip3 install scikit-learn")
    exit(1)

# ============ Step 6: 保存模型 ============
print("\n💾 Step 6: 保存模型...")

import pickle

# 保存最佳模型
model_data = {
    'stock_code': 'sh688449',
    'stock_name': '联芸科技',
    'model': best['model'],
    'scaler': scaler,
    'feature_cols': feature_cols,
    'train_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'train_accuracy': best['accuracy'],
    'train_f1': best['f1'],
}

with open('models/lianyun_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

# 保存训练数据
df.to_csv('models/lianyun_train_data.csv', index=False)

# 生成模型报告
report = {
    'stock_code': 'sh688449',
    'stock_name': '联芸科技',
    'train_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'data_range': {
        'start': df['date'].min().strftime('%Y-%m-%d'),
        'end': df['date'].max().strftime('%Y-%m-%d'),
        'samples': len(df)
    },
    'model': {
        'type': best['name'],
        'accuracy': round(best['accuracy'], 4),
        'precision': round(best['precision'], 4),
        'recall': round(best['recall'], 4),
        'f1': round(best['f1'], 4)
    },
    'features': feature_cols,
}

with open('models/lianyun_model_report.json', 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print(f"   ✅ 模型已保存：models/lianyun_model.pkl")
print(f"   ✅ 训练数据：models/lianyun_train_data.csv")
print(f"   ✅ 模型报告：models/lianyun_model_report.json")

# ============ Step 7: 生成预测 ============
print("\n📈 Step 7: 生成最新预测...")

# 使用最新数据预测
latest = df[feature_cols].iloc[-1:].values
latest_scaled = scaler.transform(latest)
prob = best['model'].predict_proba(latest_scaled)[0][1]

latest_date = df['date'].iloc[-1].strftime('%Y-%m-%d')
latest_close = df['close'].iloc[-1]

print(f"\n   📅 预测基准日：{latest_date}")
print(f"   💰 最新收盘价：¥{latest_close:.2f}")
print(f"   📊 上涨概率：{prob*100:.1f}%")
print(f"   🔮 预测方向：{'上涨' if prob > 0.5 else '下跌'}")

# 保存预测
prediction = {
    'stock_code': 'sh688449',
    'stock_name': '联芸科技',
    'predict_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'base_date': latest_date,
    'base_price': latest_close,
    'up_probability': round(prob, 4),
    'direction': '涨' if prob > 0.5 else '跌',
    'confidence': '高' if prob > 0.7 else '中' if prob > 0.5 else '低',
}

with open('predictions/lianyun_latest.json', 'w', encoding='utf-8') as f:
    json.dump(prediction, f, ensure_ascii=False, indent=2)

print(f"   ✅ 预测已保存：predictions/lianyun_latest.json")

# ============ 完成 ============
print("\n" + "="*70)
print("✅ 联芸科技量化预测模型训练完成!")
print("="*70)

print("\n📁 生成文件:")
print("   - models/lianyun_model.pkl")
print("   - models/lianyun_train_data.csv")
print("   - models/lianyun_model_report.json")
print("   - predictions/lianyun_latest.json")

print("\n🔮 最新预测:")
print(f"   联芸科技 (sh688449) 未来 5 天上涨概率：{prob*100:.1f}%")
print(f"   预测方向：{'📈 看涨' if prob > 0.5 else '📉 看跌'}")
print(f"   置信度：{'⭐⭐⭐ 高' if prob > 0.7 else '⭐⭐ 中' if prob > 0.5 else '⭐ 低'}")

print("\n" + "="*70)
