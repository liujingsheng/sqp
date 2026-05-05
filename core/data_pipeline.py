"""
数据管道 v2 — 清洗、对齐、特征工程、标签构建
严格 T → T+1，杜绝未来数据污染
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Tuple, List
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class DataPipeline:
    """数据管道：清洗 → 对齐 → 特征 → 标签"""

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent / 'data'

    def load_raw(self, symbol: str, days: int = 500) -> Optional[pd.DataFrame]:
        """加载原始数据，统一列名"""
        try:
            from src.data_loader import DataLoader
            loader = DataLoader()
            df = loader.load_price_data(symbol, days=days)
        except Exception:
            df = None

        if df is None or df.empty:
            # 从缓存读取
            for fname in [
                f'{symbol.replace(".","_")}_price_{days}d.parquet',
                f'{symbol.replace(".","_")}_daily.csv',
                f'{symbol}_daily.parquet',
            ]:
                fpath = self.data_dir / fname
                if fpath.exists():
                    if fpath.suffix == '.parquet':
                        df = pd.read_parquet(fpath)
                    else:
                        df = pd.read_csv(fpath, parse_dates=['date'])
                    break

        if df is None or df.empty:
            return None

        # 统一列名
        col_map = {
            'trade_date': 'date', 'Date': 'date', 'datetime': 'date',
            'Open': 'open', 'open': 'open', '开盘': 'open',
            'High': 'high', 'high': 'high', '最高': 'high',
            'Low': 'low', 'low': 'low', '最低': 'low',
            'Close': 'close', 'close': 'close', '收盘': 'close',
            'Volume': 'volume', 'vol': 'volume', '成交量': 'volume',
            'Amount': 'amount', 'amount': 'amount', '成交额': 'amount',
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

        # 确保日期列
        if 'date' not in df.columns:
            return None
        if not pd.api.types.is_datetime64_any_dtype(df['date']):
            df['date'] = pd.to_datetime(df['date'], errors='coerce')

        df = df.dropna(subset=['date', 'close']).sort_values('date').reset_index(drop=True)
        return df

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗数据：去缺失、去复权、异常值处理"""
        df = df.copy()

        # 必需的列
        required = ['date', 'close']
        if 'open' not in df.columns: df['open'] = df['close']
        if 'high' not in df.columns: df['high'] = df['close']
        if 'low' not in df.columns: df['low'] = df['close']
        if 'volume' not in df.columns: df['volume'] = 0

        # 前向填充缺失价格（最多3天）
        for col in ['open', 'high', 'low', 'close']:
            df[col] = df[col].ffill(limit=3)

        # 删除仍有缺失的行
        df = df.dropna(subset=['open', 'high', 'low', 'close']).reset_index(drop=True)

        # 异常值：剔除涨跌幅 > 50% 的天（新股/停牌复牌极端情况）
        df['_pct'] = df['close'].pct_change()
        extreme = df['_pct'].abs() > 0.5
        if extreme.any():
            df.loc[extreme, ['open', 'high', 'low', 'close']] = np.nan
            for col in ['open', 'high', 'low', 'close']:
                df[col] = df[col].ffill(limit=1)
        df = df.drop(columns=['_pct'])

        return df

    def build_technicals(self, df: pd.DataFrame) -> pd.DataFrame:
        """技术指标特征（只用历史数据，不用未来）"""
        df = df.copy()
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        vol = df['volume'].values

        n = len(df)

        # === 均线类（shift 确保只用过去数据）===
        for period in [5, 10, 20, 60]:
            if n >= period:
                ma = pd.Series(close).rolling(period, min_periods=period).mean()
                df[f'ma_{period}'] = ma
                # 均线偏离度
                df[f'ma_{period}_dev'] = (close - ma) / (ma + 1e-8)

        # === 波动率类 ===
        ret = pd.Series(close).pct_change()
        for period in [5, 10, 20]:
            df[f'volatility_{period}'] = ret.rolling(period, min_periods=period).std()
        df['atr_14'] = self._calc_atr(high, low, close, 14)

        # === RSI ===
        df['rsi_6'] = self._calc_rsi(close, 6)
        df['rsi_14'] = self._calc_rsi(close, 14)

        # === MACD ===
        ema12 = pd.Series(close).ewm(span=12).mean()
        ema26 = pd.Series(close).ewm(span=26).mean()
        df['macd'] = ema12 - ema26
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']

        # === KDJ ===
        low_9 = pd.Series(low).rolling(9).min()
        high_9 = pd.Series(high).rolling(9).max()
        rsv = (close - low_9) / (high_9 - low_9 + 1e-8) * 100
        df['kdj_k'] = rsv.ewm(com=2).mean()
        df['kdj_d'] = df['kdj_k'].ewm(com=2).mean()
        df['kdj_j'] = 3 * df['kdj_k'] - 2 * df['kdj_d']

        # === 成交量异常 ===
        vol_ma = pd.Series(vol).rolling(20, min_periods=10).mean()
        df['vol_ratio'] = vol / (vol_ma + 1e-8)

        # === 价格位置 ===
        for period in [20, 60]:
            ll = pd.Series(low).rolling(period).min()
            hh = pd.Series(high).rolling(period).max()
            df[f'price_pos_{period}'] = (close - ll) / (hh - ll + 1e-8)

        return df

    def build_labels(self, df: pd.DataFrame, horizons: List[int] = [1, 3, 5, 10]) -> pd.DataFrame:
        """
        构建标签（严格 T → T+H 前瞻）
        用 t 日数据预测 t+H 日收益
        horizon=1 即预测次日（T+1）
        """
        df = df.copy()
        close = df['close'].values
        for h in horizons:
            # 用 shift(-h) 获取未来 h 天后的价格
            future_close = pd.Series(close).shift(-h)
            df[f'label_return_{h}d'] = (future_close - close) / (close + 1e-8)
            # 涨跌分类（0.5% 以上为涨）
            df[f'label_up_{h}d'] = (df[f'label_return_{h}d'] > 0.005).astype(float)
        return df

    def align_features_labels(self, df: pd.DataFrame,
                               feature_cols: Optional[List[str]] = None,
                               label_col: str = 'label_return_5d') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        特征标签对齐 & 切分
        返回: train / val / test 三组 (X, y)
        保持时间顺序，禁止 shuffle
        """
        if feature_cols is None:
            feature_cols = [c for c in df.columns
                          if c not in ['date', 'open', 'high', 'low', 'close', 'volume', 'amount']
                          and not c.startswith('label_')]

        # 只保留有标签且特征完整的行
        valid = df.dropna(subset=feature_cols + [label_col])
        X = valid[feature_cols].values
        y = valid[label_col].values

        # 按时间切分（不 shuffle）
        total = len(X)
        train_end = int(total * 0.7)
        val_end = int(total * 0.85)

        return (X[:train_end], y[:train_end]), \
               (X[train_end:val_end], y[train_end:val_end]), \
               (X[val_end:], y[val_end:])

    def full_pipeline(self, symbol: str, days: int = 500) -> Optional[pd.DataFrame]:
        """完整流水线：加载 → 清洗 → 技术指标 → 标签"""
        df = self.load_raw(symbol, days)
        if df is None:
            return None
        df = self.clean(df)
        df = self.build_technicals(df)
        df = self.build_labels(df)
        # 扔掉没有特征的初始行（技术指标有 warmup 期）
        feature_cols = [c for c in df.columns if not c.startswith('label_')
                       and c not in ['date', 'open', 'high', 'low', 'close', 'volume', 'amount']]
        df = df.dropna(subset=feature_cols).reset_index(drop=True)
        return df

    # ---- 辅助方法 ----
    @staticmethod
    def _calc_rsi(close: np.ndarray, period: int = 14) -> pd.Series:
        diff = pd.Series(close).diff()
        gain = diff.clip(lower=0).rolling(period).mean()
        loss = diff.clip(upper=0).abs().rolling(period).mean()
        rs = gain / (loss + 1e-8)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _calc_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> pd.Series:
        c_prev = pd.Series(close).shift(1)
        tr = pd.concat([
            pd.Series(high) - pd.Series(low),
            (pd.Series(high) - c_prev).abs(),
            (pd.Series(low) - c_prev).abs()
        ], axis=1).max(axis=1)
        return tr.rolling(period).mean()
