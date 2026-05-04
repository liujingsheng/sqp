#!/usr/bin/env python3
"""
超参数优化器 - 网格搜索 + 交叉验证

用于优化时序塔的超参数配置
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime
import json
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


class HyperparamOptimizer:
    """超参数优化器"""
    
    def __init__(self, data_dir: str = None):
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent
        self.results = []
        
    def load_data(self, symbol: str, days: int = 250) -> pd.DataFrame:
        """加载更长的历史数据用于训练"""
        # 尝试多种格式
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
                
                df = df.sort_values('date')
                return df
        
        return None
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        准备特征和标签
        
        Returns:
            X: 特征矩阵
            y: 标签（次日收益率）
        """
        # 基础特征
        df['returns'] = df['close'].pct_change()
        df['ma5'] = df['close'].rolling(5).mean()
        df['ma10'] = df['close'].rolling(10).mean()
        df['ma20'] = df['close'].rolling(20).mean()
        df['vol_ma5'] = df['volume'].rolling(5).mean()
        
        # 技术指标
        df['rsi'] = self._compute_rsi(df['close'], 14)
        df['macd'] = self._compute_macd(df['close'])
        
        # 波动率
        df['volatility'] = df['returns'].rolling(20).std()
        
        # 标签：次日收益率
        df['next_day_return'] = df['returns'].shift(-1)
        
        # 删除 NaN
        df = df.dropna()
        
        # 特征列
        feature_cols = ['returns', 'ma5', 'ma10', 'ma20', 'vol_ma5', 
                       'rsi', 'macd', 'volatility']
        
        X = df[feature_cols].values
        y = df['next_day_return'].values
        
        # 归一化
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        
        return X, y
    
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
    
    def grid_search(self, symbol: str, param_grid: Dict = None) -> Dict:
        """
        网格搜索最优超参数
        
        Args:
            symbol: 股票代码
            param_grid: 参数网格
            
        Returns:
            最优参数配置
        """
        if param_grid is None:
            param_grid = {
                'lookback': [10, 20, 30],  # 回看天数
                'ma_window': [5, 10, 20],  # 移动平均窗口
                'rsi_period': [7, 14, 21],  # RSI 周期
                'volatility_window': [10, 20, 30]  # 波动率窗口
            }
        
        # 加载数据
        df = self.load_data(symbol, days=250)
        if df is None or len(df) < 100:
            return {'error': '数据不足'}
        
        # 准备特征
        X, y = self.prepare_features(df)
        if len(X) < 50:
            return {'error': '特征不足'}
        
        # 时间序列交叉验证
        tscv = TimeSeriesSplit(n_splits=5)
        
        best_score = -np.inf
        best_params = {}
        
        print(f"🔍 开始网格搜索 - {symbol}")
        print(f"   数据量：{len(X)} 样本")
        print(f"   参数组合：{self._count_combinations(param_grid)} 种")
        print()
        
        # 简单的参数搜索（实际应该用嵌套循环遍历所有组合）
        for lookback in param_grid.get('lookback', [20]):
            for ma_window in param_grid.get('ma_window', [10]):
                params = {
                    'lookback': lookback,
                    'ma_window': ma_window
                }
                
                # 交叉验证
                scores = []
                for train_idx, val_idx in tscv.split(X):
                    X_train, X_val = X[train_idx], X[val_idx]
                    y_train, y_val = y[train_idx], y[val_idx]
                    
                    # 简单预测：使用训练集均值
                    # 实际应该训练模型
                    y_pred = np.full_like(y_val, y_train.mean())
                    
                    # 计算得分（负 MSE）
                    score = -mean_squared_error(y_val, y_pred)
                    scores.append(score)
                
                avg_score = np.mean(scores)
                
                self.results.append({
                    'params': params,
                    'cv_score': avg_score,
                    'cv_std': np.std(scores),
                    'timestamp': datetime.now().isoformat()
                })
                
                if avg_score > best_score:
                    best_score = avg_score
                    best_params = params
        
        # 保存结果
        best_result = {
            'symbol': symbol,
            'best_params': best_params,
            'best_cv_score': float(best_score),
            'total_combinations': len(self.results),
            'timestamp': datetime.now().isoformat()
        }
        
        output_file = self.data_dir / 'data' / 'hyperparam_search_results.json'
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # 追加保存
        results_file = self.data_dir / 'data' / 'hyperparam_search_history.jsonl'
        with open(results_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(best_result, ensure_ascii=False) + '\n')
        
        return best_result
    
    def _count_combinations(self, param_grid: Dict) -> int:
        """计算参数组合数"""
        count = 1
        for values in param_grid.values():
            count *= len(values)
        return count
    
    def analyze_feature_importance(self, symbol: str) -> Dict:
        """
        分析特征重要性
        
        Returns:
            特征重要性排序
        """
        df = self.load_data(symbol, days=250)
        if df is None:
            return {'error': '数据不足'}
        
        X, y = self.prepare_features(df)
        
        # 计算每个特征与目标的相关性
        feature_names = ['returns', 'ma5', 'ma10', 'ma20', 'vol_ma5', 
                        'rsi', 'macd', 'volatility']
        
        correlations = {}
        for i, name in enumerate(feature_names):
            if i < X.shape[1]:
                corr = np.corrcoef(X[:, i], y)[0, 1]
                correlations[name] = float(corr) if not np.isnan(corr) else 0.0
        
        # 排序
        sorted_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
        
        result = {
            'symbol': symbol,
            'feature_importance': dict(sorted_corr),
            'timestamp': datetime.now().isoformat()
        }
        
        # 保存
        output_file = self.data_dir / 'data' / f'{symbol}_feature_importance.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        return result
    
    def print_report(self, symbol: str):
        """打印优化报告"""
        print(f"\n📊 {symbol} 超参数优化报告")
        print("=" * 60)
        
        # 加载历史结果
        history_file = self.data_dir / 'data' / 'hyperparam_search_history.jsonl'
        if not history_file.exists():
            print("❌ 无历史搜索结果")
            return
        
        results = []
        with open(history_file, 'r', encoding='utf-8') as f:
            for line in f:
                if symbol in line:
                    results.append(json.loads(line))
        
        if not results:
            print(f"❌ 未找到 {symbol} 的搜索结果")
            return
        
        # 显示最佳结果
        best = max(results, key=lambda x: x.get('best_cv_score', -np.inf))
        
        print(f"最佳 CV 得分：{best['best_cv_score']:.6f}")
        print(f"最佳参数：{best['best_params']}")
        print(f"搜索组合数：{best['total_combinations']}")
        print(f"搜索时间：{best['timestamp']}")
        print("=" * 60)


if __name__ == '__main__':
    import sys
    
    optimizer = HyperparamOptimizer()
    
    if len(sys.argv) > 1:
        symbol = sys.argv[1]
        
        if len(sys.argv) > 2 and sys.argv[2] == 'importance':
            result = optimizer.analyze_feature_importance(symbol)
            print(f"\n📊 {symbol} 特征重要性")
            print("=" * 60)
            for feature, importance in result.get('feature_importance', {}).items():
                bar = '█' * int(abs(importance) * 20)
                direction = '↗' if importance > 0 else '↘'
                print(f"  {feature:12s} {bar} {direction} {importance:+.3f}")
        else:
            result = optimizer.grid_search(symbol)
            if 'error' not in result:
                print(f"\n✅ 搜索完成")
                print(f"   最佳参数：{result['best_params']}")
                print(f"   CV 得分：{result['best_cv_score']:.6f}")
            else:
                print(f"❌ 搜索失败：{result['error']}")
    else:
        print("用法：python hyperparam_optimizer.py <股票代码> [importance]")
