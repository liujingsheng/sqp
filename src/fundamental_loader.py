#!/usr/bin/env python3
"""
基本面数据加载器 P4
提供 PE/PB/ROE/营收增速/净利增速等基本面因子
数据源: akshare 财务数据
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Optional, List
import pickle
import json


class FundamentalLoader:
    """基本面因子加载器"""

    def __init__(self, cache_dir: str = None):
        if cache_dir is None:
            cache_dir = Path(__file__).parent.parent / 'data' / 'fundamental'
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache = {}

    def get_fundamental_factors(self, symbol: str) -> Dict[str, float]:
        """
        获取股票的基本面因子

        Returns:
            dict with keys:
                pe_ttm, pb, ps, roe, roa, gross_margin, net_margin,
                revenue_growth_yoy, profit_growth_yoy,
                debt_to_equity, current_ratio,
                pe_percentile, pb_percentile
        """
        code = self._clean_symbol(symbol)
        cache_file = self.cache_dir / f'{code}_fundamental.json'

        # 尝试从缓存加载
        if cache_file.exists():
            try:
                with open(cache_file) as f:
                    data = json.load(f)
                age = (datetime.now() - datetime.fromisoformat(data['fetch_time'])).days
                if age < 7:  # 7天内有效
                    return data['factors']
            except Exception:
                pass

        # 尝试用 akshare 获取
        factors = self._fetch_from_akshare(symbol, code)

        # 缓存
        try:
            with open(cache_file, 'w') as f:
                json.dump({
                    'fetch_time': datetime.now().isoformat(),
                    'symbol': symbol,
                    'factors': {k: float(v) if v is not None else 0.0
                               for k, v in factors.items()}
                }, f, ensure_ascii=False)
        except Exception:
            pass

        return factors

    def _clean_symbol(self, symbol: str) -> str:
        return symbol.replace('.SH', '').replace('.SZ', '').replace('.HK', '')

    def _fetch_from_akshare(self, symbol: str, code: str) -> Dict[str, float]:
        """从 akshare 获取基本面数据"""
        factors = {
            'pe_ttm': 0.0, 'pb': 0.0, 'ps': 0.0,
            'roe': 0.0, 'roa': 0.0,
            'gross_margin': 0.0, 'net_margin': 0.0,
            'revenue_growth_yoy': 0.0, 'profit_growth_yoy': 0.0,
            'debt_to_equity': 0.0, 'current_ratio': 0.0,
            'pe_percentile': 0.5, 'pb_percentile': 0.5,
        }

        try:
            import akshare as ak

            # 1. 财务指标 (ths 接口，报告期数据)
            try:
                fin_df = ak.stock_financial_abstract_ths(symbol=code, indicator='按报告期')
                if fin_df is not None and len(fin_df) > 0:
                    # 取最新一期
                    latest = fin_df.iloc[-1]
                    roe_raw = latest.get('净资产收益率', 0)
                    factors['roe'] = self._parse_pct(roe_raw)
                    factors['net_margin'] = self._parse_pct(latest.get('销售净利率', 0))
                    factors['gross_margin'] = self._parse_pct(latest.get('销售毛利率', 0))
                    factors['debt_to_equity'] = self._parse_pct(latest.get('资产负债率', 0))
                    # 增长: 对比上一期
                    if len(fin_df) >= 2:
                        prev = fin_df.iloc[-2]
                        rev_now = self._parse_value(latest.get('营业总收入', '0'))
                        rev_prev = self._parse_value(prev.get('营业总收入', '0'))
                        if rev_prev > 0:
                            factors['revenue_growth_yoy'] = float(np.clip((rev_now - rev_prev) / rev_prev, -1, 5))
                        prof_now = self._parse_value(latest.get('净利润', '0'))
                        prof_prev = self._parse_value(prev.get('净利润', '0'))
                        if prof_prev > 0:
                            factors['profit_growth_yoy'] = float(np.clip((prof_now - prof_prev) / prof_prev, -1, 5))
            except Exception:
                pass

            # 2. 实时估值 (新浪接口更稳定)
            try:
                prefix = 'sh' if code.startswith('6') else 'sz'
                import requests
                url = f'https://hq.sinajs.cn/list={prefix}{code}'
                resp = requests.get(url, timeout=5,
                                   headers={'Referer': 'https://finance.sina.com.cn'})
                if resp.text and '=' in resp.text:
                    parts = resp.text.split('"')[1].split(',')
                    if len(parts) > 3:
                        price = float(parts[3]) if parts[3] else 0
                        # 用价格/每股收益逆推PE (简化)
                        factors['pb'] = 0  # 新浪不直接提供PE
            except Exception:
                pass

        except ImportError:
            pass
        except Exception:
            pass

        return factors

    @staticmethod
    def _parse_pct(val) -> float:
        """解析百分比字符串 '23.38%' → 0.2338"""
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return 0.0
        if isinstance(val, (int, float)):
            return float(val) / 100.0 if abs(float(val)) > 1 else float(val)
        if isinstance(val, str):
            val = val.replace('%', '').replace(',', '')
            try:
                return float(val) / 100.0
            except ValueError:
                return 0.0
        return 0.0

    @staticmethod
    def _parse_value(val) -> float:
        """解析金额字符串 '1.47亿' → 147000000"""
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return 0.0
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            multipliers = {'亿': 1e8, '万': 1e4, '千': 1e3}
            for unit, mul in multipliers.items():
                if unit in val:
                    try:
                        return float(val.replace(unit, '').replace(',', '')) * mul
                    except ValueError:
                        pass
            try:
                return float(val.replace(',', ''))
            except ValueError:
                return 0.0
        return 0.0

    def get_industry_pe(self, symbol: str) -> Optional[float]:
        """获取同行业平均PE用于估值对比"""
        code = self._clean_symbol(symbol)
        cache_file = self.cache_dir / f'industry_pe_{code[:2]}.json'

        if cache_file.exists():
            try:
                with open(cache_file) as f:
                    data = json.load(f)
                if (datetime.now() - datetime.fromisoformat(data['time'])).days < 30:
                    return data['industry_pe']
            except Exception:
                pass

        return None

    def score_fundamentals(self, factors: Dict[str, float]) -> Dict[str, float]:
        """
        将基本面因子转换为 0-1 得分

        Returns:
            dict: 各基本面维度得分 + 综合得分
        """
        scores = {}

        # ROE: 越高越好 (0-0.30 → 0.1-0.9)
        roe = factors.get('roe', 0)
        scores['roe_score'] = float(np.clip(roe * 3.0 + 0.1, 0.1, 0.9))

        # 盈利增长: 正增长加分
        rev_g = factors.get('revenue_growth_yoy', 0)
        prof_g = factors.get('profit_growth_yoy', 0)
        growth = rev_g * 0.4 + prof_g * 0.6
        scores['growth_score'] = float(np.clip(growth * 2.0 + 0.5, 0.15, 0.85))

        # 估值: PE分位数越低越好
        pe_pct = factors.get('pe_percentile', 0.5)
        scores['value_score'] = float(1.0 - pe_pct)  # 低PE → 高得分

        # 质量: 毛利率 + 负债率
        gm = factors.get('gross_margin', 0)
        de = factors.get('debt_to_equity', 0.5)
        quality = gm * 0.5 + (1.0 - min(de, 1.0)) * 0.5
        scores['quality_score'] = float(np.clip(quality, 0.15, 0.85))

        # 综合基本面得分
        scores['composite'] = float(
            scores['roe_score'] * 0.30 +
            scores['growth_score'] * 0.30 +
            scores['value_score'] * 0.20 +
            scores['quality_score'] * 0.20
        )

        return scores
