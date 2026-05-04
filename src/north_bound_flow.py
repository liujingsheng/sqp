"""
北向资金流向因子 - 实时追踪沪深港通资金
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, Optional


class NorthBoundFlow:
    """北向资金流向分析器"""

    def __init__(self):
        self.cache_dir = Path(__file__).parent.parent / 'data' / 'north_bound'
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_north_flow(self, days: int = 30) -> Dict:
        """
        获取北向资金流向数据
        
        Returns: {
            'total_in': float,    # 累计净买入
            'daily_avg': float,   # 日均净买入
            'trend': str,         # 趋势方向
            'top_buy': [...],     # 买入TOP10
            'top_sell': [...],    # 卖出TOP10
            'sector_flow': {...}, # 行业资金分布
        }
        """
        result = {
            'total_in': 0.0,
            'daily_avg': 0.0,
            'trend': 'neutral',
            'strength': 0.5,
            'last_5d': [],
            'top_buy': [],
            'top_sell': [],
            'sector_flow': {},
        }

        try:
            # 使用 akshare 获取北向资金数据
            import akshare as ak
            df = ak.stock_hsgt_hist_em(symbol="沪股通")
            if df is not None and len(df) > 0:
                df['date'] = pd.to_datetime(df['日期'])
                df['value'] = pd.to_numeric(df['当日成交净买额'], errors='coerce')
                # 过滤 NaN（节假日无数据）
                df = df.dropna(subset=['value'])
                df = df.tail(days)

                if len(df) == 0:
                    return result

                total = df['value'].sum()
                avg = total / max(len(df), 1)
                last5 = df.tail(min(5, len(df)))['value'].sum()

                # 趋势判断
                if total > 0:
                    trend = 'inflow' if avg > 5 else 'neutral'
                else:
                    trend = 'outflow'

                strength = min(abs(total) / 200, 1.0)  # 200亿为满格

                result.update({
                    'total_in': round(float(total), 2),
                    'daily_avg': round(float(avg), 2),
                    'trend': trend,
                    'strength': round(float(strength), 2),
                    'last_5d': round(float(last5), 2),
                })

            # 获取北向资金持仓TOP
            try:
                hold = ak.stock_hsgt_individual_em()
                if hold is not None:
                    hold = hold.sort_values('持仓市值', ascending=False)
                    result['top_buy'] = hold.head(10).to_dict('records')
            except:
                pass

        except Exception as e:
            result['error'] = str(e)

        return result

    def get_stock_north_flow(self, symbol: str) -> Optional[Dict]:
        """获取单只股票的北向资金流向"""
        try:
            import akshare as ak
            df = ak.stock_hsgt_individual_em()
            if df is None:
                return None

            # 匹配股票
            code = symbol.replace('.SZ', '').replace('.SH', '')
            mask = df['code'].astype(str).str.contains(code)
            if not mask.any():
                return None

            row = df[mask].iloc[0]
            return {
                'hold_value': float(row.get('持仓市值', 0)),
                'hold_ratio': float(row.get('占流通比', 0)),
                'daily_change': float(row.get('日变动', 0)),
            }
        except Exception:
            return None

    def get_sector_flow_adjustment(self, sector: str) -> float:
        """根据行业北向资金流向返回权重调整系数"""
        flow = self.get_north_flow()
        if 'sector_flow' not in flow:
            return 1.0

        sector_map = {
            '半导体': '电子',
            '白酒': '食品饮料',
            '医药': '医药生物',
            '新能源': '电力设备',
            '银行': '银行',
            '保险': '非银金融',
            '家电': '家用电器',
            '汽车': '汽车',
        }
        mapped = sector_map.get(sector, sector)
        sf = flow.get('sector_flow', {})
        sector_val = sf.get(mapped, 0)

        if abs(sector_val) < 1:
            return 1.0
        return 1.0 + (sector_val / 100) * 0.1  # ±10%

    def get_factor_score(self, stock_code: str, stock_sector: str = '') -> float:
        """
        返回北向资金因子得分 (0~1)
        用于集成到因子塔评分
        """
        # 大盘北向趋势
        flow = self.get_north_flow()
        trend_score = 0.5
        if flow['trend'] == 'inflow':
            trend_score = 0.5 + flow['strength'] * 0.3
        elif flow['trend'] == 'outflow':
            trend_score = 0.5 - flow['strength'] * 0.3

        # 个股北向
        stock_flow = self.get_stock_north_flow(stock_code)
        if stock_flow:
            hold_ratio = stock_flow.get('hold_ratio', 0)
            daily_change = stock_flow.get('daily_change', 0)
            stock_score = min(hold_ratio / 10, 1.0) * 0.5
            if daily_change > 0:
                stock_score += 0.2
            return min(trend_score * 0.4 + stock_score * 0.6, 1.0)

        return trend_score


if __name__ == '__main__':
    nf = NorthBoundFlow()
    flow = nf.get_north_flow()
    print(f"北向资金趋势: {flow['trend']}")
    print(f"累计净买入: {flow['total_in']}亿")
    print(f"近5日: {flow['last_5d']}亿")
    print(f"强度: {flow['strength']:.0%}")
