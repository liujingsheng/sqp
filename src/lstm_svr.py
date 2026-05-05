"""
LSTM → SVR 两阶段预测
阶段1: LSTM 抓时间序列特征（趋势/季节性/周期）
阶段2: SVR 对 LSTM 残差做非线性修正

核心逻辑：
  1. LSTM 输出预测价格序列
  2. 提取 LSTM 隐层特征 + 原始技术指标作为 SVR 输入
  3. SVR 预测修正量，叠加到 LSTM 输出上
"""
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, List
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

try:
    from sklearn.svm import SVR
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False
    print("⚠️ sklearn 未安装，SVR 回退到无修正模式")


class LSTM_SVR_Ensemble:
    """
    LSTM → SVR 两阶段集成
    
    用法：
      ensemble = LSTM_SVR_Ensemble()
      ensemble.train(price_df)
      corrected_prices, correction = ensemble.correct(lstm_prices, df)
    """

    def __init__(self, svr_params: Optional[Dict] = None):
        self.svr = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.svr_params = svr_params or {
            'kernel': 'rbf',
            'C': 10.0,
            'epsilon': 0.01,
            'gamma': 'scale'
        }

    def _extract_features(self, df: pd.DataFrame, lstm_pred: np.ndarray) -> np.ndarray:
        """
        构建 SVR 输入特征：
        - LSTM 预测价格
        - 最近 N 日收益率
        - 技术指标（从 df 取）
        - 波动率
        """
        close = df['close'].values
        n = len(close)
        features = []

        for i in range(n):
            row = []
            # 1. LSTM 预测价格（当前 index 对应的预测值）
            pred_idx = min(i, len(lstm_pred) - 1)
            row.append(lstm_pred[pred_idx] if not np.isnan(lstm_pred[pred_idx]) else close[i])

            # 2. 最近收益率
            for lag in [1, 3, 5, 10]:
                if i >= lag:
                    ret = (close[i] - close[i - lag]) / close[i - lag]
                else:
                    ret = 0.0
                row.append(ret)

            # 3. 均线偏离度
            for ma_period in [5, 10, 20]:
                if i >= ma_period:
                    ma = close[i - ma_period:i].mean()
                    row.append((close[i] - ma) / ma)
                else:
                    row.append(0.0)

            # 4. 波动率
            for vol_period in [5, 10]:
                if i >= vol_period:
                    returns = np.diff(close[i - vol_period:i]) / close[i - vol_period:i - 1]
                    row.append(np.std(returns))
                else:
                    row.append(0.0)

            # 5. 技术指标（如果 df 里有）
            for col in ['rsi_14', 'macd', 'macd_hist', 'kdj_k', 'vol_ratio', 'atr_14']:
                if col in df.columns and not pd.isna(df[col].iloc[i]):
                    row.append(float(df[col].iloc[i]))
                else:
                    row.append(0.0)

            features.append(row)

        return np.array(features)

    def train(self, df: pd.DataFrame, lstm_predictions: np.ndarray,
              validation_split: float = 0.2) -> Dict:
        """
        训练 SVR 修正器
        
        Args:
            df: 历史价格 DataFrame
            lstm_predictions: LSTM 对各历史价格点的预测值
            validation_split: 验证集比例
            
        Returns:
            训练指标
        """
        if not SKLEARN_OK:
            self.is_trained = False
            return {'trained': False, 'reason': 'sklearn 不可用'}

        close = df['close'].values
        n = len(close)

        # 对齐预测和实际值
        min_len = min(n, len(lstm_predictions))
        close = close[-min_len:]
        lstm_pred = lstm_predictions[-min_len:]

        # 构建特征
        X = self._extract_features(df.tail(min_len).reset_index(drop=True), lstm_pred)

        # 目标：LSTM 预测误差 = 实际价格 - LSTM 预测价格
        y = close - lstm_pred[:len(close)]

        # 过滤无效值
        valid = ~(np.isnan(y) | np.isnan(X).any(axis=1))
        X, y = X[valid], y[valid]

        if len(X) < 10:
            self.is_trained = False
            return {'trained': False, 'reason': f'有效样本不足 ({len(X)})'}

        # 切分
        split = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        # 标准化
        self.scaler.fit(X_train)
        X_train_s = self.scaler.transform(X_train)
        X_val_s = self.scaler.transform(X_val)

        # 训练 SVR
        self.svr = SVR(**self.svr_params)
        self.svr.fit(X_train_s, y_train)

        # 评估
        train_pred = self.svr.predict(X_train_s)
        val_pred = self.svr.predict(X_val_s)

        train_mae = np.mean(np.abs(train_pred - y_train))
        val_mae = np.mean(np.abs(val_pred - y_val))
        train_r2 = 1 - np.sum((train_pred - y_train) ** 2) / np.sum((y_train - y_train.mean()) ** 2)
        val_r2 = 1 - np.sum((val_pred - y_val) ** 2) / np.sum((y_val - y_val.mean()) ** 2)

        self.is_trained = True

        return {
            'trained': True,
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'train_mae': float(train_mae),
            'val_mae': float(val_mae),
            'train_r2': float(train_r2),
            'val_r2': float(val_r2),
            'svr_params': self.svr_params
        }

    def correct(self, lstm_pred: np.ndarray, df: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """
        对 LSTM 预测结果做 SVR 修正

        Args:
            lstm_pred: LSTM 预测价格序列（未来 H 天）
            df: 最新一个窗口的价格数据

        Returns:
            corrected_prices: 修正后的预测价格
            correction_magnitude: 修正幅度（相对百分比）
        """
        if not self.is_trained or self.svr is None:
            return lstm_pred, 0.0

        # 提取特征
        X = self._extract_features(df, lstm_pred)
        X_s = self.scaler.transform(X)

        # 预测修正量
        correction = self.svr.predict(X_s)

        # 修正后价格
        min_len = min(len(lstm_pred), len(correction))
        corrected = lstm_pred[:min_len] + correction[:min_len]

        # 修正幅度
        mag = float(np.mean(np.abs(correction[:min_len]) / lstm_pred[:min_len]))

        return corrected, mag

    def train_and_correct(self, df: pd.DataFrame, lstm_predictions: np.ndarray,
                          future_lstm: np.ndarray, df_future: pd.DataFrame) -> Tuple[np.ndarray, Dict]:
        """
        一键两阶段：训练 + 修正
        """
        metrics = self.train(df, lstm_predictions)
        corrected = self.correct(future_lstm, df_future)[0]
        return corrected, metrics

    def save(self, path: str):
        """保存 SVR 模型"""
        if self.svr is None:
            return
        import joblib
        model_dir = Path(path).parent
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'svr': self.svr,
            'scaler': self.scaler,
            'params': self.svr_params
        }, path)

    def load(self, path: str):
        """加载 SVR 模型"""
        import joblib
        data = joblib.load(path)
        self.svr = data['svr']
        self.scaler = data['scaler']
        self.svr_params = data['params']
        self.is_trained = True
