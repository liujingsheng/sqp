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
        """技术指标特征（35维增强版 — P0-1 特征工程升级）

        Categories:
          基础价量 (6):   ma_dev_5/10/20/60, price_pos_20/60
          波动率   (4):   volatility_5/10/20, atr_14_ratio
          动量     (6):   rsi_6/14, macd/signal/hist, kdj_k/d/j
          换手资金 (4):   vol_ratio, vol_ma5_ratio, turnover_est, net_money_flow_5d, large_order_bias
          量价形态 (4):   price_vol_corr, obv_change_5d, vol_squeeze_5_20
          趋势质量 (3):   adx_14, trend_strength, ma_alignment
          尾部风险 (5):   cvar_95_20d, max_drawdown_20d, skewness_20d, kurtosis_20d
          模式识别 (4):   williams_r, cci, donchian_pos, vwap_dev
        """
        df = df.copy()
        close_s = pd.Series(df['close'].values)
        high_s = pd.Series(df['high'].values)
        low_s = pd.Series(df['low'].values)
        vol_s = pd.Series(df['volume'].values)
        amt_s = pd.Series(df['amount'].values) if 'amount' in df.columns else None

        n = len(df)
        returns_s = close_s.pct_change()

        # ======================================================================
        # [1/7] 基础价量特征 (6维) — 均线偏离度 + 价格区间位置
        # ======================================================================
        for period in [5, 10, 20, 60]:
            if n >= period:
                ma = close_s.rolling(period, min_periods=period).mean()
                df[f'ma_dev_{period}'] = (close_s - ma) / (ma + 1e-8)

        for period in [20, 60]:
            ll = low_s.rolling(period).min()
            hh = high_s.rolling(period).max()
            df[f'price_pos_{period}'] = (close_s - ll) / (hh - ll + 1e-8)

        # ======================================================================
        # [2/7] 波动率特征 (4维) — 波动率 + ATR相对值
        # ======================================================================
        for period in [5, 10, 20]:
            df[f'volatility_{period}'] = returns_s.rolling(period, min_periods=period).std()
        atr_vals = self._calc_atr(high_s.values, low_s.values, close_s.values, 14)
        df['atr_14_ratio'] = atr_vals / (close_s.values + 1e-8)

        # ======================================================================
        # [3/7] 动量特征 (6维) — RSI + MACD + KDJ
        # ======================================================================
        df['rsi_6'] = self._calc_rsi(close_s.values, 6)
        df['rsi_14'] = self._calc_rsi(close_s.values, 14)

        ema12 = close_s.ewm(span=12).mean()
        ema26 = close_s.ewm(span=26).mean()
        macd_line = ema12 - ema26
        df['macd'] = macd_line
        df['macd_signal'] = macd_line.ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']

        low_9 = low_s.rolling(9).min()
        high_9 = high_s.rolling(9).max()
        rsv = (close_s - low_9) / (high_9 - low_9 + 1e-8) * 100
        df['kdj_k'] = rsv.ewm(com=2).mean()
        df['kdj_d'] = df['kdj_k'].ewm(com=2).mean()
        df['kdj_j'] = 3 * df['kdj_k'] - 2 * df['kdj_d']

        # ======================================================================
        # [4/7] 换手资金特征 (5维) — 新增
        # ======================================================================
        vol_ma5 = vol_s.rolling(5, min_periods=3).mean()
        vol_ma20 = vol_s.rolling(20, min_periods=10).mean()
        df['vol_ratio'] = vol_s / (vol_ma20 + 1e-8)
        df['vol_ma5_ratio'] = vol_s / (vol_ma5 + 1e-8)

        if amt_s is not None:
            amt_ma20 = amt_s.rolling(20, min_periods=10).mean()
            df['turnover_est'] = amt_s / (amt_ma20 + 1e-8)
        else:
            df['turnover_est'] = vol_s / (vol_ma20 + 1e-8)

        price_delta = close_s.diff()
        money_flow = price_delta * vol_s
        df['net_money_flow_5d'] = money_flow.rolling(5).sum() / (vol_s.rolling(5).mean() * close_s + 1e-8)

        large_order_raw = (high_s - low_s) / (close_s + 1e-8) * vol_s / (vol_ma20 + 1e-8)
        df['large_order_bias'] = large_order_raw.rolling(5).mean()

        # ======================================================================
        # [5/7] 量价形态特征 (4维) — 新增
        # ======================================================================
        df['price_vol_corr'] = close_s.rolling(5).corr(vol_s)

        direction = np.sign(close_s.diff().fillna(0))
        obv = (vol_s * direction).cumsum()
        df['obv_change_5d'] = (obv - obv.shift(5)) / (obv.shift(5).abs() + 1e-8)

        df['vol_squeeze_5_20'] = returns_s.rolling(5).std() / (returns_s.rolling(20).std() + 1e-8)

        # ======================================================================
        # [6/7] 趋势质量特征 (3维) — 新增
        # ======================================================================
        up_move = high_s.diff()
        down_move = low_s.diff().abs()
        plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
        pdi = plus_dm.rolling(14).mean() / (pd.Series(atr_vals) + 1e-10) * 100
        ndi = minus_dm.rolling(14).mean() / (pd.Series(atr_vals) + 1e-10) * 100
        dx = (abs(pdi - ndi) / (pdi + ndi + 1e-10) * 100)
        df['adx_14'] = dx

        ma5 = close_s.rolling(5).mean()
        ma10 = close_s.rolling(10).mean()
        ma20 = close_s.rolling(20).mean()
        df['trend_strength'] = ((close_s > ma5).astype(int)
                                + (ma5 > ma10).astype(int)
                                + (ma10 > ma20).astype(int)) / 3.0

        df['ma_alignment'] = ((ma5 - ma10).abs() / (ma10 + 1e-8)
                              + (ma10 - ma20).abs() / (ma20 + 1e-8))

        # ======================================================================
        # [7/7] 尾部风险 + 模式识别 (9维) — 新增
        # ======================================================================
        def _cvar(arr):
            if len(arr) < 1:
                return 0.0
            q = np.quantile(arr, 0.05)
            tail = arr[arr <= q]
            return -tail.mean() if len(tail) > 0 else 0.0

        df['cvar_95_20d'] = returns_s.rolling(20).apply(_cvar, raw=True)

        df['max_drawdown_20d'] = returns_s.rolling(20).apply(
            lambda x: (x / np.maximum.accumulate(x) - 1).min(), raw=True
        )

        df['skewness_20d'] = returns_s.rolling(20).skew()
        df['kurtosis_20d'] = returns_s.rolling(20).kurt()

        hh_14 = high_s.rolling(14).max()
        ll_14 = low_s.rolling(14).min()
        df['williams_r'] = -100 * (hh_14 - close_s) / (hh_14 - ll_14 + 1e-8)

        tp = (high_s + low_s + close_s) / 3
        ma_tp = tp.rolling(20).mean()
        md = tp.rolling(20).std(ddof=0)
        df['cci'] = (tp - ma_tp) / (0.015 * md + 1e-8)

        dc_high = high_s.rolling(20).max()
        dc_low = low_s.rolling(20).min()
        df['donchian_pos'] = (close_s - dc_low) / (dc_high - dc_low + 1e-8)

        if amt_s is not None:
            vwap = (amt_s.rolling(20).sum()) / (vol_s.rolling(20).sum() + 1e-8)
        else:
            vwap = close_s.rolling(20).mean()
        df['vwap_dev'] = (close_s - vwap) / (vwap + 1e-8)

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
        if len(valid) < 10:
            # 特征太少，可能是 warmup 期不足
            return (np.array([[]]), np.array([])), (np.array([[]]), np.array([])), (np.array([[]]), np.array([]))
        X = valid[feature_cols].values
        y = valid[label_col].values

        # 按时间切分（不 shuffle）
        total = len(X)
        train_end = int(total * 0.7)
        val_end = int(total * 0.85)

        return (X[:train_end], y[:train_end]), \
               (X[train_end:val_end], y[train_end:val_end]), \
               (X[val_end:], y[val_end:])

    @staticmethod
    def _infer_exchange(symbol: str) -> str:
        """从股票代码推断交易所"""
        code = symbol.strip().upper().replace('.SH', '').replace('.SZ', '')
        if code.startswith(('60', '688', '689')):
            return 'SH'
        if code.startswith(('00', '30', '002', '003', '300', '301', '399')):
            return 'SZ'
        return 'SZ'  # 默认深交所

    @staticmethod
    def _infer_industry_group(symbol: str) -> str:
        """从股票代码推断所属行业（简化版）
        使用常见行业龙头映射 + 代码库匹配
        """
        code = symbol.strip().upper().replace('.SH', '').replace('.SZ', '')
        # 行业映射规则
        industry_stocks = {
            # 用已知龙头反推行业
            '600519': '白酒', '000858': '白酒', '000568': '白酒', '600809': '白酒', '002304': '白酒',
            '300750': '新能源', '002594': '新能源', '601012': '新能源', '300274': '新能源', '688599': '新能源',
            '600276': '医药', '300760': '医药', '000538': '医药', '300015': '医药', '002007': '医药',
            '601318': '金融', '600036': '金融', '601166': '金融', '600030': '金融', '601398': '金融',
            '002475': '消费电子', '002241': '消费电子', '600745': '消费电子', '601138': '消费电子',
            '000333': '家电', '000651': '家电', '002032': '家电', '600690': '家电',
            '600585': '建材', '601899': '有色', '002709': '化工', '600309': '化工',
            '600104': '汽车', '000625': '汽车', '601238': '汽车',
            '600941': '通信', '300628': '通信',
            '601988': '金融', '601398': '金融', '601939': '金融',
            '688981': '半导体', '688012': '半导体', '603501': '半导体', '002049': '半导体',
            '600588': '计算机', '002230': '计算机', '000977': '计算机',
            '300059': '金融', '000002': '地产',
            '600028': '石化', '601857': '石化',
            '002714': '农牧', '300498': '农牧',
        }
        return industry_stocks.get(code, '')

    def add_market_context(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """
        添加大盘/板块上下文特征 (P1-2)

        新增6维上下文特征:
          - benchmark_return_1d: 大盘指数日收益
          - benchmark_return_5d: 大盘5日累计收益
          - sector_return_1d: 板块指数日收益（如有）
          - relative_strength: 个股 vs 大盘相对强度
          - benchmark_volatility: 大盘波动率
          - market_regime: 市场状态 (0=震荡, 1=上升, -1=下降)
        """
        df = df.copy()
        close = df['close'].values
        dates = df['date'].values

        # --- 1. 获取大盘指数数据 ---
        exchange = self._infer_exchange(symbol)
        bench_symbol = '000001.SH' if exchange == 'SH' else '399001.SZ'

        bench_df = self.load_raw(bench_symbol, days=len(df) + 60)
        if bench_df is not None:
            bench_df = bench_df.drop_duplicates(subset=['date']).sort_values('date')
            # 对齐到个股日期
            bench_series = pd.merge(
                df[['date']], bench_df[['date', 'close']],
                on='date', how='left'
            )['close']

            # 如果完全没对齐上（日期范围不重叠），回退到填充0
            if bench_series.notna().sum() == 0:
                df['benchmark_return_1d'] = 0.0
                df['benchmark_return_5d'] = 0.0
                df['benchmark_volatility'] = 0.0
                df['market_regime'] = 0.0
            else:
                bench_aligned = bench_series.ffill().fillna(bench_series.dropna().iloc[0]).values

                bench_return = np.diff(bench_aligned, prepend=bench_aligned[0]) / (bench_aligned + 1e-8)
                df['benchmark_return_1d'] = bench_return

                bench_ret_5d = pd.Series(bench_aligned).pct_change(5).fillna(0).values
                df['benchmark_return_5d'] = bench_ret_5d

                bench_vol = pd.Series(bench_return).rolling(20).std().fillna(0).values
                df['benchmark_volatility'] = bench_vol

                bench_ma20 = pd.Series(bench_aligned).rolling(20).mean().bfill().values
                bench_ma60 = pd.Series(bench_aligned).rolling(60).mean().bfill().values
                regime = np.zeros_like(bench_aligned)
                for i in range(60, len(bench_aligned)):
                    if bench_aligned[i] > bench_ma20[i] > bench_ma60[i]:
                        regime[i] = 1.0
                    elif bench_aligned[i] < bench_ma20[i] < bench_ma60[i]:
                        regime[i] = -1.0
                    else:
                        regime[i] = 0.0
                df['market_regime'] = regime
        else:
            df['benchmark_return_1d'] = 0.0
            df['benchmark_return_5d'] = 0.0
            df['benchmark_volatility'] = 0.0
            df['market_regime'] = 0.0

        # --- 2. 板块强度 ---
        industry = self._infer_industry_group(symbol)
        if industry:
            # 用行业龙头股近似板块收益
            industry_df = self._get_industry_proxy(industry, dates)
            if industry_df is not None:
                sec_close = industry_df.values
                sec_ret = np.diff(sec_close, prepend=sec_close[0]) / (sec_close + 1e-8)
                df['sector_return_1d'] = sec_ret
            else:
                df['sector_return_1d'] = df['benchmark_return_1d']
        else:
            df['sector_return_1d'] = df['benchmark_return_1d']

        # --- 3. 相对强度: 个股 vs 大盘 ---
        stock_ret = np.diff(close, prepend=close[0]) / (close + 1e-8)
        alpha = stock_ret - df['benchmark_return_1d'].values
        # 20日滚动 Alpha
        df['relative_strength'] = pd.Series(alpha).rolling(20).mean().fillna(0).values

        return df

    def _get_industry_proxy(self, industry: str, dates: np.ndarray) -> Optional[pd.Series]:
        """获取行业代理指数（用行业龙头股的等权均价）"""
        industry_components = {
            '白酒': ['600519.SH', '000858.SZ', '000568.SZ', '600809.SH', '002304.SZ'],
            '新能源': ['300750.SZ', '002594.SZ', '601012.SH', '300274.SZ', '688599.SH'],
            '医药': ['600276.SH', '300760.SZ', '000538.SZ', '300015.SZ', '002007.SZ'],
            '金融': ['601318.SH', '600036.SH', '601166.SH', '600030.SH', '601398.SH'],
            '半导体': ['688981.SH', '688012.SH', '603501.SH', '002049.SZ', '600703.SH'],
            '消费电子': ['002475.SZ', '002241.SZ', '600745.SH', '601138.SH'],
            '家电': ['000333.SZ', '000651.SZ', '002032.SZ', '600690.SH'],
            '汽车': ['600104.SH', '000625.SZ', '601238.SH'],
            '通信': ['600941.SH', '300628.SZ', '002916.SZ'],
            '化工': ['600309.SH', '002709.SZ', '601899.SH'],
            '地产': ['000002.SZ', '600048.SH', '001979.SZ'],
            '计算机': ['600588.SH', '002230.SZ', '000977.SZ'],
            '有色': ['601899.SH', '600547.SH', '002460.SZ'],
            '农牧': ['002714.SZ', '300498.SZ', '000876.SZ'],
            '建材': ['600585.SH', '000786.SZ', '002271.SZ'],
        }
        components = industry_components.get(industry, [])
        if not components:
            return None

        # 尝试用第一个成分股获取数据
        for comp in components:
            try:
                comp_df = self.load_raw(comp, days=len(dates) + 60)
                if comp_df is not None and len(comp_df) > 0:
                    comp_df = comp_df.drop_duplicates(subset=['date']).sort_values('date')
                    aligned = pd.merge(
                        pd.DataFrame({'date': dates}), comp_df[['date', 'close']],
                        on='date', how='left'
                    )['close']
                    if aligned.notna().sum() > len(dates) * 0.5:
                        return aligned.ffill()
            except Exception:
                continue
        return None

    def full_pipeline(self, symbol: str, days: int = 500,
                       add_context: bool = True) -> Optional[pd.DataFrame]:
        """完整流水线：加载 → 清洗 → 技术指标 → 市场上下文 → 标签"""
        df = self.load_raw(symbol, days)
        if df is None:
            return None
        df = self.clean(df)
        df = self.build_technicals(df)
        if add_context:
            df = self.add_market_context(df, symbol)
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
