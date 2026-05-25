#!/usr/bin/env python3
"""
重新训练所有股票的XGBoost因子模型 (改进B+C)
- 使用增强后的48维特征
- XGBClassifier + 正则化(max_depth=5, min_child_weight=3, subsample=0.8)
- 保存到 models/{code}_factor.pkl
"""
import sys, os, warnings, json, pickle, argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTHONWARNINGS'] = 'ignore'

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_loader import DataLoader
from factor_tower import FactorTower

try:
    import xgboost as xgb
except ImportError:
    print("请先安装 xgboost: pip install xgboost")
    sys.exit(1)

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'
MODELS_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────
#  特征列表 (必须与factor_tower._compute_ml_features一致)
# ──────────────────────────────────────────────
FEATURE_NAMES_33 = [
    'ret_5d', 'ret_10d', 'ret_20d', 'ret_60d',
    'vol_5d', 'vol_20d', 'vol_60d', 'atr_ratio',
    'vol_ratio_5_20', 'vol_ratio_5_60', 'volume_change_5d',
    'amount_ma5', 'amount_ratio',
    'ma5_dev', 'ma10_dev', 'ma20_dev', 'ma60_dev', 'ma_bull_alignment',
    'rsi_6', 'rsi_12', 'rsi_14', 'rsi_24',
    'high_low_ratio_20', 'price_position_20',
    'macd_dif', 'macd_dif_norm',
    'up_streak_5d', 'up_streak_10d',
    'turn_5d', 'turn_20d', 'turn_ratio',
    'amplitude', 'amplitude_ma5',
]

FEATURE_NAMES_NEW = [
    'obv_change_5d', 'obv_price_divergence',
    'vpt_change_5d',
    'vol_acceleration', 'vol_ratio_10_20',
    'price_volume_corr',
    'vol_percentile_60d', 'vol_skew_20_60',
    'volume_percentile_60d',
    'price_position_60d',
    'price_ma60_ratio',
    'ret_acceleration_5_20',
    'risk_adjusted_return_20d',
    'mfi_14', 'mfi_norm',
    'upper_shadow_ratio', 'lower_shadow_ratio',
    'volume_skewness',
]

# V5.5 新增: 资金流向/北向资金代理/融资余额代理/聪明钱指数
FEATURE_NAMES_V55 = [
    'northbound_proxy', 'northbound_change_5d',
    'margin_balance_proxy', 'margin_change_rate',
    'smart_money_index',
    'fund_flow_strength',
    'large_order_flow',
]

ALL_FEATURE_NAMES = FEATURE_NAMES_33 + FEATURE_NAMES_NEW + FEATURE_NAMES_V55
EXPECTED_FEATURE_COUNT = len(ALL_FEATURE_NAMES)  # 58 (33+18+7)


def compute_training_features(df: pd.DataFrame, code: str) -> Optional[pd.DataFrame]:
    """
    为整个DataFrame逐日计算特征矩阵.
    使用FactorTower._compute_ml_features的相同逻辑, 确保推理时一致.

    Returns:
        DataFrame with columns = ALL_FEATURE_NAMES, index aligned to df
    """
    tower = FactorTower(code=code)
    tower.feature_names = ALL_FEATURE_NAMES  # 保证特征名顺序一致

    rows = []
    valid_indices = []

    for i in range(60, len(df)):
        window = df.iloc[:i + 1].copy().reset_index(drop=True)
        try:
            feat = tower._compute_ml_features(window)
            if feat.shape[1] == EXPECTED_FEATURE_COUNT:
                rows.append(feat[0])
                valid_indices.append(i)
            else:
                print(f"    特征维度不匹配: got {feat.shape[1]}, expected {EXPECTED_FEATURE_COUNT} at index {i}")
        except Exception as e:
            continue

    if not rows:
        return None

    result_df = pd.DataFrame(rows, columns=ALL_FEATURE_NAMES, index=df.index[valid_indices])
    return result_df


def create_labels(df: pd.DataFrame, forecast_horizon: int = 5) -> pd.Series:
    """
    创建标签: 未来horizon天收益率 > 0 → 1, 否则 0
    """
    future_ret = df['close'].pct_change(forecast_horizon).shift(-forecast_horizon)
    labels = (future_ret > 0).astype(int)
    return labels


def train_one_stock(code: str, symbol: str, force_retrain: bool = False,
                    test_size: float = 0.2, verbose: bool = True) -> Dict:
    """
    训练单只股票的XGBoost因子模型.

    Returns:
        dict with model training metrics
    """
    model_path = MODELS_DIR / f'{code}_factor.pkl'

    if model_path.exists() and not force_retrain:
        if verbose:
            print(f"  ⏭️  模型已存在, 跳过: {model_path.name}")
        return {'code': code, 'status': 'skipped'}

    if verbose:
        print(f"  🚀 训练 {code} ({symbol})...")

    # 1. 加载数据
    try:
        loader = DataLoader(source='akshare', cache_dir=str(DATA_DIR))
        df = loader.load_price_data(symbol, days=730)
    except Exception as e:
        if verbose:
            print(f"  ❌ 数据加载失败: {e}")
        return {'code': code, 'status': 'error', 'error': str(e)}

    if df is None or len(df) < 120:
        if verbose:
            print(f"  ❌ 数据不足: {len(df) if df is not None else 0}")
        return {'code': code, 'status': 'error', 'error': 'insufficient_data'}

    if verbose:
        print(f"     加载了 {len(df)} 条数据")

    # 2. 计算特征
    feature_df = compute_training_features(df, code)
    if feature_df is None or len(feature_df) < 50:
        if verbose:
            print(f"  ❌ 特征计算失败: {len(feature_df) if feature_df is not None else 0}")
        return {'code': code, 'status': 'error', 'error': 'feature_computation_failed'}

    # 3. 创建标签
    labels = create_labels(df)
    labels_aligned = labels.loc[feature_df.index].dropna()

    # 对齐特征和标签
    common_idx = feature_df.index.intersection(labels_aligned.index)
    X = feature_df.loc[common_idx].values.astype(np.float64)
    y = labels_aligned.loc[common_idx].values.astype(np.int32)

    if len(X) < 50:
        if verbose:
            print(f"  ❌ 有效样本不足: {len(X)}")
        return {'code': code, 'status': 'error', 'error': 'insufficient_samples'}

    # 检查类别平衡
    pos_ratio = y.mean()
    if verbose:
        print(f"     样本: {len(X)}, 上涨比例: {pos_ratio:.1%}")

    # 4. 时序划分: 前70%训练(early stopping), 中间10%验证(early stopping), 最后20%测试(独立评估)
    split_idx = int(len(X) * (1 - test_size))
    early_stop_split = int(len(X) * 0.7)
    X_train, X_es, X_val = X[:early_stop_split], X[early_stop_split:split_idx], X[split_idx:]
    y_train, y_es, y_val = y[:early_stop_split], y[early_stop_split:split_idx], y[split_idx:]

    scale_pos_weight = np.clip((len(y_train) - y_train.sum()) / max(y_train.sum(), 1), 0.5, 3.0)

    # 5. XGBoost分类器: 正则化 + Early Stopping
    try:
        model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=5, min_child_weight=5,
            subsample=0.75, colsample_bytree=0.7,
            learning_rate=0.03,
            gamma=0.3, reg_alpha=1.0, reg_lambda=3.0,
            scale_pos_weight=scale_pos_weight,
            eval_metric=['logloss', 'error'],
            early_stopping_rounds=25,
            random_state=42, n_jobs=4, verbosity=0,
        )

        model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_es, y_es)],
            verbose=False,
        )

        best_n = model.best_iteration + 1 if hasattr(model, 'best_iteration') and model.best_iteration else 200
        train_pred = (model.predict_proba(X_train)[:, 1] > 0.5).astype(int)
        val_pred = (model.predict_proba(X_val)[:, 1] > 0.5).astype(int)
        val_proba = model.predict_proba(X_val)[:, 1]

        train_acc = (train_pred == y_train).mean()
        val_acc = (val_pred == y_val).mean()
        val_dir_acc = (val_pred == y_val).mean()

        if verbose:
            print(f"     train_acc={train_acc:.1%}, val_acc={val_acc:.1%}, val_dir_acc={val_dir_acc:.1%}")

    except Exception as e:
        if verbose:
            print(f"  ❌ 训练失败: {e}")
        return {'code': code, 'status': 'error', 'error': str(e)}

    # 6. 计算特征均值/标准差 (推理时标准化用)
    feature_means = np.mean(X_train, axis=0).tolist()
    feature_stds = np.std(X_train, axis=0).tolist()

    # 7. 保存模型
    save_data = {
        'code': code,
        'model': model,
        'model_type': 'XGBClassifier',
        'feature_names': ALL_FEATURE_NAMES,
        'feature_means': feature_means,
        'feature_stds': feature_stds,
        'metrics': {
            'train_acc': float(train_acc),
            'val_acc': float(val_acc),
            'val_dir_acc': float(val_dir_acc),
            'val_logloss': float(model.evals_result()['validation_1']['logloss'][-1]) if 'validation_1' in model.evals_result() else 0,
            'train_logloss': float(model.evals_result()['validation_0']['logloss'][-1]) if 'validation_0' in model.evals_result() else 0,
            'n_samples': int(len(X)),
            'pos_ratio': float(pos_ratio),
        },
        'train_time': datetime.now().isoformat(),
    }

    try:
        with open(model_path, 'wb') as f:
            pickle.dump(save_data, f)
        if verbose:
            print(f"  ✅ 已保存: {model_path.name}")
    except Exception as e:
        if verbose:
            print(f"  ❌ 保存失败: {e}")
        return {'code': code, 'status': 'error', 'error': str(e)}

    return {
        'code': code,
        'status': 'trained',
        'val_dir_acc': float(val_dir_acc),
        'val_acc': float(val_acc),
        'train_acc': float(train_acc),
        'n_samples': int(len(X)),
    }


def load_stock_pool(pool_path: Path) -> List[Dict]:
    """加载股票池"""
    with open(pool_path) as f:
        pool = json.load(f)
    stocks = []
    for item in pool.get('watchlist', []):
        symbol = item.get('symbol', '')
        if symbol:
            code = symbol.replace('.SH', '').replace('.SZ', '')
            stocks.append({
                'code': code,
                'symbol': f"{code}.SH" if code.startswith(('60', '68')) else f"{code}.SZ",
                'name': item.get('name', ''),
            })
    return stocks


def main():
    parser = argparse.ArgumentParser(description='重新训练所有股票的XGBoost因子模型')
    parser.add_argument('--force', action='store_true', help='强制重新训练(覆盖已有)')
    parser.add_argument('--codes', nargs='+', help='只训练指定股票代码(空格分隔)')
    parser.add_argument('--test-size', type=float, default=0.2, help='验证集比例(默认0.2)')
    args = parser.parse_args()

    # 加载股票池
    pool_path = BASE_DIR / 'stock_pool.json'
    if not pool_path.exists():
        print(f"❌ 未找到股票池: {pool_path}")
        sys.exit(1)

    stocks = load_stock_pool(pool_path)
    print(f"\n{'='*60}")
    print(f"  因子模型训练脚本 — 改进B+C")
    print(f"  🎯 特征维度: {EXPECTED_FEATURE_COUNT} ({len(FEATURE_NAMES_33)}基础 + {len(FEATURE_NAMES_NEW)}新增)")
    print(f"  📊 股票数量: {len(stocks)}")
    print(f"  🏋️  V5.5 XGBoost: depth=5 m_child=5 α=1.0 λ=3.0 γ=0.3 early=25")
    print(f"{'='*60}\n")

    # 过滤
    if args.codes:
        stocks = [s for s in stocks if s['code'] in args.codes]
        print(f"  🔍 过滤后: {len(stocks)} 只股票\n")

    # 训练
    results = []
    for i, stock in enumerate(stocks):
        print(f"\n[{i+1}/{len(stocks)}] ", end='')
        result = train_one_stock(
            stock['code'], stock['symbol'],
            force_retrain=args.force,
            test_size=args.test_size,
        )
        results.append(result)

        # 简短状态
        status = result.get('status', '?')
        if status == 'trained':
            print(f"      val_dir_acc={result['val_dir_acc']:.1%}")
        elif status == 'skipped':
            pass
        else:
            print(f"      ❌ {result.get('error', 'unknown')}")

    # 汇总
    trained = [r for r in results if r.get('status') == 'trained']
    skipped = [r for r in results if r.get('status') == 'skipped']
    errors = [r for r in results if r.get('status') == 'error']

    print(f"\n{'='*60}")
    print(f"  训练完成!")
    print(f"  ✅ 成功: {len(trained)}")
    print(f"  ⏭️  跳过: {len(skipped)}")
    print(f"  ❌ 失败: {len(errors)}")
    if trained:
        avg_dir_acc = np.mean([r['val_dir_acc'] for r in trained])
        avg_val_acc = np.mean([r['val_acc'] for r in trained])
        avg_train_acc = np.mean([r['train_acc'] for r in trained])
        print(f"\n  平均指标:")
        print(f"    val_dir_acc: {avg_dir_acc:.1%}")
        print(f"    val_acc:     {avg_val_acc:.1%}")
        print(f"    train_acc:   {avg_train_acc:.1%}")
        print(f"    (目标: val_dir_acc > 65%)")
    if errors:
        print(f"\n  失败股票:")
        for r in errors:
            print(f"    {r['code']}: {r.get('error', '?')}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
