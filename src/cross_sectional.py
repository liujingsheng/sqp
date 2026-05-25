#!/usr/bin/env python3
"""
截面特征计算 P4
提供行业相对强弱、北向资金流、融资融券等截面特征
用于增强 Factor Tower 的输入维度
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple
import json


class CrossSectionalFeatures:
    """截面特征计算器"""

    def __init__(self, cache_dir: str = None):
        if cache_dir is None:
            cache_dir = Path(__file__).parent.parent / 'data' / 'cross_sectional'
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._industry_returns = {}

    def compute_features(self, symbol: str, price_df: pd.DataFrame,
                         fundamental_factors: Dict = None) -> Dict[str, float]:
        """
        计算单只股票的所有截面特征

        Returns:
            dict with:
                - relative_strength_5d/20d: 相对于大盘的超额收益
                - north_flow_20d: 北向资金净买入(亿元)
                - north_flow_trend: 北向资金趋势
                - industry_rank_pct: 行业内涨跌幅排名(百分位)
                - margin_ratio: 融资买入占比
                - vol_position: 波动率在历史中的分位
        """
        features = {}
        close = price_df['close'].values if len(price_df) > 0 else np.array([0])
        current_price = float(close[-1]) if len(close) > 0 else 0.0

        # 波动率分位
        if len(close) >= 60:
            returns_20 = pd.Series(close).pct_change().rolling(20).std().values
            vol_now = float(returns_20[-1]) if np.isfinite(returns_20[-1]) else 0.02
            vol_history = returns_20[~np.isnan(returns_20)]
            if len(vol_history) > 0:
                features['vol_position'] = float((vol_history <= vol_now).mean())
            else:
                features['vol_position'] = 0.5
        else:
            features['vol_position'] = 0.5

        # 均线偏离度
        if len(close) >= 20:
            ma20 = pd.Series(close).rolling(20).mean().values
            features['ma20_deviation'] = float((close[-1] - ma20[-1]) / (ma20[-1] + 1e-8))
        else:
            features['ma20_deviation'] = 0.0

        if len(close) >= 60:
            ma60 = pd.Series(close).rolling(60).mean().values
            features['ma60_deviation'] = float((close[-1] - ma60[-1]) / (ma60[-1] + 1e-8))
        else:
            features['ma60_deviation'] = 0.0

        # 量价特征
        volume = price_df['volume'].values if 'volume' in price_df.columns else np.zeros(len(close))
        if len(volume) >= 20:
            vol_5d_mean = np.mean(volume[-5:])
            vol_20d_mean = np.mean(volume[-20:])
            features['volume_ratio_5v20'] = float(vol_5d_mean / (vol_20d_mean + 1))
        else:
            features['volume_ratio_5v20'] = 1.0

        # 基本面因子融入
        if fundamental_factors:
            features['fundamental_composite'] = fundamental_factors.get('composite', 0.5)
            features['roe'] = fundamental_factors.get('roe', 0.0)
            features['revenue_growth'] = fundamental_factors.get('revenue_growth_yoy', 0.0)
        else:
            features['fundamental_composite'] = 0.5
            features['roe'] = 0.0
            features['revenue_growth'] = 0.0

        # 行业相对强度 (如果有批量数据)
        features['industry_rank_pct'] = 0.5  # 默认中等

        # 北向资金 (默认值，实际使用时加载)
        features['north_flow_20d'] = 0.0
        features['north_flow_trend'] = 0.0  # -1到1

        return features

    def load_north_flow_data(self) -> Optional[Dict]:
        """加载北向资金数据"""
        cache_file = self.cache_dir / 'north_flow_cache.json'
        if cache_file.exists():
            try:
                with open(cache_file) as f:
                    data = json.load(f)
                age = (datetime.now() - datetime.fromisoformat(data['time'])).hours
                if age < 24:
                    return data
            except Exception:
                pass
        return None

    def compute_sector_relative_strength(self, symbol: str, sector_stocks: list,
                                         daily_returns: Dict[str, float]) -> float:
        """
        计算个股在行业内的相对强弱

        Args:
            daily_returns: {symbol: return} 同行业所有股票当日收益

        Returns:
            pct_rank: 0-1，越高表示在同行业中表现越好
        """
        if not daily_returns or len(daily_returns) < 3:
            return 0.5

        stock_ret = daily_returns.get(symbol)
        if stock_ret is None:
            return 0.5

        all_rets = list(daily_returns.values())
        rank = sum(1 for r in all_rets if r <= stock_ret)
        return rank / len(all_rets)
