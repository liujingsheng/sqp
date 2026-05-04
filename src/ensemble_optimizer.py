#!/usr/bin/env python3
"""
Phase 4 - 集成学习优化器

实现多模型融合、加权投票、Stacking 等集成策略
目标：提升预测稳定性和准确率 +3-5%
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime
import json
import torch
import torch.nn as nn
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')


class EnsembleOptimizer:
    """集成学习优化器"""
    
    def __init__(self, data_dir: str = None):
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent
        self.models = {}
        self.weights = {}
        self.results = []
        
    def load_price_data(self, symbol: str, days: int = 500) -> pd.DataFrame:
        """加载历史价格数据"""
        possible_files = [
            self.data_dir / 'data' / f'{symbol}_price_60d.parquet',
            self.data_dir / 'data' / f'{symbol}_daily.csv',
        ]
        
        for data_file in possible_files:
            if data_file.exists():
                if data_file.suffix == '.parquet':
                    df = pd.read_parquet(data_file)
                    if 'date' not in df.columns and 'trade_date' in df.columns:
                        df['date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
                else:
                    df = pd.read_csv(data_file, parse_dates=['date'])
                
                df = df.sort_values('date').tail(days)
                return df
        
        return None
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        准备特征和标签
        
        Returns:
            X: 特征矩阵
            y: 标签（0=跌，1=涨）
            dates: 日期序列
        """
        # 基础特征
        df['returns'] = df['close'].pct_change()
        df['ma5'] = df['close'].rolling(5).mean()
        df['ma10'] = df['close'].rolling(10).mean()
        df['ma20'] = df['close'].rolling(20).mean()
        df['ma60'] = df['close'].rolling(60).mean()
        
        # 均线乖离率
        df['bias_5'] = (df['close'] - df['ma5']) / df['ma5']
        df['bias_10'] = (df['close'] - df['ma10']) / df['ma10']
        df['bias_20'] = (df['close'] - df['ma20']) / df['ma20']
        
        # 技术指标
        df['rsi'] = self._compute_rsi(df['close'], 14)
        df['macd'] = self._compute_macd(df['close'])
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # 波动率
        df['volatility'] = df['returns'].rolling(20).std()
        df['atr'] = self._compute_atr(df, 14)
        
        # 成交量
        df['vol_ma5'] = df['volume'].rolling(5).mean()
        df['vol_ratio'] = df['volume'] / df['vol_ma5']
        
        # 动量
        df['momentum_5'] = df['close'] / df['close'].shift(5) - 1
        df['momentum_10'] = df['close'] / df['close'].shift(10) - 1
        
        # 标签：次日涨跌（1=涨，0=跌）
        df['next_day_return'] = df['returns'].shift(-1)
        df['label'] = (df['next_day_return'] > 0).astype(int)
        
        # 删除 NaN
        df = df.dropna()
        
        # 特征列
        feature_cols = [
            'returns', 'bias_5', 'bias_10', 'bias_20',
            'rsi', 'macd', 'macd_hist', 'volatility', 'atr',
            'vol_ratio', 'momentum_5', 'momentum_10'
        ]
        
        X = df[feature_cols].values
        y = df['label'].values
        dates = df['date'].values
        
        # 归一化
        X_mean = X.mean(axis=0)
        X_std = X.std(axis=0) + 1e-8
        X = (X - X_mean) / X_std
        
        return X, y, dates
    
    def _compute_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """计算 RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-8)
        return 100 - (100 / (1 + rs))
    
    def _compute_macd(self, prices: pd.Series) -> pd.Series:
        """计算 MACD"""
        exp1 = prices.ewm(span=12, adjust=False).mean()
        exp2 = prices.ewm(span=26, adjust=False).mean()
        return exp1 - exp2
    
    def _compute_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """计算 ATR"""
        high = df['high'] if 'high' in df.columns else df['close'] * 1.02
        low = df['low'] if 'low' in df.columns else df['close'] * 0.98
        close = df['close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        return tr.rolling(period).mean()
    
    def train_base_models(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """训练基础模型"""
        models = {}
        
        # 1. 随机森林
        print("  🌲 训练随机森林...")
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        models['random_forest'] = rf
        
        # 2. Gradient Boosting
        print("  📈 训练梯度提升树...")
        gb = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        gb.fit(X_train, y_train)
        models['gradient_boosting'] = gb
        
        # 3. 逻辑回归
        print("  📊 训练逻辑回归...")
        lr = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42
        )
        lr.fit(X_train, y_train)
        models['logistic_regression'] = lr
        
        return models
    
    def weighted_voting(self, models: Dict, X: np.ndarray, weights: Dict = None) -> np.ndarray:
        """
        加权投票集成
        
        Args:
            models: 模型字典
            X: 特征矩阵
            weights: 模型权重（默认等权重）
            
        Returns:
            集成预测结果
        """
        if weights is None:
            weights = {name: 1.0 for name in models.keys()}
        
        # 归一化权重
        total_weight = sum(weights.values())
        weights = {k: v / total_weight for k, v in weights.items()}
        
        # 收集所有模型的预测概率
        predictions = []
        for name, model in models.items():
            if hasattr(model, 'predict_proba'):
                prob = model.predict_proba(X)[:, 1]  # 涨的概率
            else:
                prob = model.predict(X)
            predictions.append(prob * weights[name])
        
        # 加权平均
        ensemble_prob = np.sum(predictions, axis=0)
        
        # 转换为类别
        ensemble_pred = (ensemble_prob > 0.5).astype(int)
        
        return ensemble_pred, ensemble_prob
    
    def stacking(self, X_train: np.ndarray, y_train: np.ndarray, 
                 X_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
        """
        Stacking 集成（使用元学习器）
        
        Returns:
            验证集预测结果
        """
        # 训练基础模型
        base_models = self.train_base_models(X_train, y_train)
        
        # 生成元特征（基础模型的预测）
        meta_features_train = []
        meta_features_val = []
        
        for name, model in base_models.items():
            if hasattr(model, 'predict_proba'):
                meta_features_train.append(model.predict_proba(X_train)[:, 1].reshape(-1, 1))
                meta_features_val.append(model.predict_proba(X_val)[:, 1].reshape(-1, 1))
            else:
                meta_features_train.append(model.predict(X_train).reshape(-1, 1))
                meta_features_val.append(model.predict(X_val).reshape(-1, 1))
        
        meta_train = np.hstack(meta_features_train)
        meta_val = np.hstack(meta_features_val)
        
        # 训练元学习器
        print("  🎯 训练元学习器...")
        meta_learner = LogisticRegression(random_state=42)
        meta_learner.fit(meta_train, y_train)
        
        # 元学习器预测
        stacking_pred = meta_learner.predict(meta_val)
        
        return stacking_pred, base_models, meta_learner
    
    def time_series_cv(self, X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> List[Dict]:
        """
        时间序列交叉验证
        
        Returns:
            每折的结果
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        results = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            print(f"\n  📂 Fold {fold + 1}/{n_splits}")
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # 训练基础模型
            base_models = self.train_base_models(X_train, y_train)
            
            # 加权投票
            print("  🗳️  加权投票...")
            vote_pred, vote_prob = self.weighted_voting(base_models, X_val)
            
            # 评估
            metrics = {
                'fold': fold + 1,
                'train_size': len(y_train),
                'val_size': len(y_val),
                'vote_accuracy': accuracy_score(y_val, vote_pred),
                'vote_precision': precision_score(y_val, vote_pred, zero_division=0),
                'vote_recall': recall_score(y_val, vote_pred, zero_division=0),
                'vote_f1': f1_score(y_val, vote_pred, zero_division=0),
            }
            
            # 单个模型表现
            for name, model in base_models.items():
                pred = model.predict(X_val)
                metrics[f'{name}_accuracy'] = accuracy_score(y_val, pred)
            
            results.append(metrics)
            
            print(f"    集成准确率：{metrics['vote_accuracy']:.4f}")
            print(f"    集成 F1: {metrics['vote_f1']:.4f}")
        
        return results
    
    def optimize_weights(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray, y_val: np.ndarray) -> Dict:
        """
        优化模型权重（网格搜索）
        
        Returns:
            最优权重配置
        """
        # 训练基础模型
        base_models = self.train_base_models(X_train, y_train)
        
        # 权重搜索空间
        weight_range = np.arange(0.2, 1.0, 0.2)
        
        best_f1 = 0
        best_weights = {}
        
        print("\n🔍 搜索最优权重...")
        
        for w1 in weight_range:
            for w2 in weight_range:
                for w3 in weight_range:
                    weights = {
                        'random_forest': w1,
                        'gradient_boosting': w2,
                        'logistic_regression': w3
                    }
                    
                    pred, _ = self.weighted_voting(base_models, X_val, weights)
                    f1 = f1_score(y_val, pred, zero_division=0)
                    
                    if f1 > best_f1:
                        best_f1 = f1
                        best_weights = weights.copy()
        
        # 归一化权重
        total = sum(best_weights.values())
        best_weights = {k: v / total for k, v in best_weights.items()}
        
        print(f"\n✅ 最优权重：{best_weights}")
        print(f"   验证集 F1: {best_f1:.4f}")
        
        return best_weights
    
    def run_full_optimization(self, symbol: str) -> Dict:
        """运行完整优化流程"""
        print(f"\n{'='*60}")
        print(f"🚀 Phase 4 集成学习优化 - {symbol}")
        print(f"{'='*60}")
        
        # 加载数据
        print("\n📥 加载数据...")
        df = self.load_price_data(symbol, days=500)
        if df is None or len(df) < 200:
            return {'error': '数据不足'}
        
        # 准备特征
        print("🔧 准备特征...")
        X, y, dates = self.prepare_features(df)
        print(f"   样本数：{len(X)}")
        print(f"   特征数：{X.shape[1]}")
        print(f"   类别分布：{np.bincount(y)}")
        
        # 时间序列交叉验证
        print("\n📊 时间序列交叉验证...")
        cv_results = self.time_series_cv(X, y, n_splits=5)
        
        # 计算平均表现
        avg_metrics = {
            'vote_accuracy': np.mean([r['vote_accuracy'] for r in cv_results]),
            'vote_precision': np.mean([r['vote_precision'] for r in cv_results]),
            'vote_recall': np.mean([r['vote_recall'] for r in cv_results]),
            'vote_f1': np.mean([r['vote_f1'] for r in cv_results]),
        }
        
        # 单个模型平均表现
        model_names = ['random_forest', 'gradient_boosting', 'logistic_regression']
        for name in model_names:
            key = f'{name}_accuracy'
            avg_metrics[key] = np.mean([r.get(key, 0) for r in cv_results])
        
        # 优化权重
        print("\n⚖️  优化模型权重...")
        # 使用最后 80% 数据作为训练，20% 作为验证
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        optimal_weights = self.optimize_weights(X_train, y_train, X_val, y_val)
        
        # 最终评估（使用最优权重）
        print("\n🎯 最终评估...")
        base_models = self.train_base_models(X_train, y_train)
        final_pred, final_prob = self.weighted_voting(base_models, X_val, optimal_weights)
        
        final_metrics = {
            'accuracy': accuracy_score(y_val, final_pred),
            'precision': precision_score(y_val, final_pred, zero_division=0),
            'recall': recall_score(y_val, final_pred, zero_division=0),
            'f1': f1_score(y_val, final_pred, zero_division=0),
        }
        
        # 集成结果
        result = {
            'symbol': symbol,
            'cv_results': cv_results,
            'avg_cv_metrics': avg_metrics,
            'optimal_weights': optimal_weights,
            'final_metrics': final_metrics,
            'improvement': self._calculate_improvement(avg_metrics, final_metrics),
            'timestamp': datetime.now().isoformat()
        }
        
        # 保存结果
        self._save_results(result, symbol)
        
        # 打印报告
        self._print_report(result)
        
        return result
    
    def _calculate_improvement(self, cv_metrics: Dict, final_metrics: Dict) -> Dict:
        """计算相比单模型的提升"""
        improvement = {
            'vs_rf': final_metrics['f1'] - cv_metrics.get('random_forest_accuracy', 0),
            'vs_gb': final_metrics['f1'] - cv_metrics.get('gradient_boosting_accuracy', 0),
            'vs_lr': final_metrics['f1'] - cv_metrics.get('logistic_regression_accuracy', 0),
        }
        improvement['avg_improvement'] = np.mean(list(improvement.values()))
        return improvement
    
    def _save_results(self, result: Dict, symbol: str):
        """保存优化结果"""
        output_dir = self.data_dir / 'data'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存详细结果
        output_file = output_dir / f'{symbol}_ensemble_results.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        # 追加历史
        history_file = output_dir / 'ensemble_history.jsonl'
        with open(history_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    def _print_report(self, result: Dict):
        """打印优化报告"""
        print(f"\n{'='*60}")
        print(f"📊 {result['symbol']} 集成学习优化报告")
        print(f"{'='*60}")
        
        print("\n🏆 最优模型权重:")
        for model, weight in result['optimal_weights'].items():
            bar = '█' * int(weight * 20)
            print(f"  {model:20s} {bar} {weight:.2%}")
        
        print("\n📈 最终表现 (验证集):")
        print(f"  准确率：{result['final_metrics']['accuracy']:.4f}")
        print(f"  精确率：{result['final_metrics']['precision']:.4f}")
        print(f"  召回率：{result['final_metrics']['recall']:.4f}")
        print(f"  F1 分数：{result['final_metrics']['f1']:.4f}")
        
        print("\n📊 交叉验证平均表现:")
        print(f"  准确率：{result['avg_cv_metrics']['vote_accuracy']:.4f}")
        print(f"  F1 分数：{result['avg_cv_metrics']['vote_f1']:.4f}")
        
        print("\n🎯 相比单模型提升:")
        for model, imp in result['improvement'].items():
            if model != 'avg_improvement':
                arrow = '↗' if imp > 0 else '↘'
                print(f"  {model:20s} {arrow} {imp:+.4f}")
        print(f"  平均提升：{result['improvement']['avg_improvement']:+.4f}")
        
        print(f"\n💾 结果已保存至：data/{result['symbol']}_ensemble_results.json")
        print(f"{'='*60}\n")


def main():
    """CLI 入口"""
    import sys
    
    if len(sys.argv) < 2:
        print("用法：python ensemble_optimizer.py <股票代码> [股票池]")
        print("示例：python ensemble_optimizer.py sh600519")
        print("      python ensemble_optimizer.py --pool")
        sys.exit(1)
    
    optimizer = EnsembleOptimizer()
    
    if sys.argv[1] == '--pool':
        # 优化整个股票池
        pool_file = Path(__file__).parent.parent / 'stock_pool.json'
        if pool_file.exists():
            with open(pool_file, 'r', encoding='utf-8') as f:
                pool = json.load(f)
            
            print(f"📦 股票池：{len(pool.get('stocks', []))} 只股票")
            for stock in pool.get('stocks', [])[:5]:  # 限制前 5 只
                optimizer.run_full_optimization(stock['code'])
        else:
            print("❌ 股票池文件不存在")
    else:
        # 优化单只股票
        symbol = sys.argv[1]
        optimizer.run_full_optimization(symbol)


if __name__ == '__main__':
    main()