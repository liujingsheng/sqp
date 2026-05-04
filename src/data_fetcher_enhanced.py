#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版数据获取模块
支持多时间周期、多股票、历史数据获取
"""

import requests
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np

class EnhancedDataFetcher:
    """增强版数据获取器"""
    
    def __init__(self):
        self.base_url = "http://qt.gtimg.cn"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
        # 多时间周期配置
        self.time_periods = {
            '1m': {'lines': 240, 'desc': '1 分钟 K 线'},    # 4 小时
            '5m': {'lines': 48, 'desc': '5 分钟 K 线'},     # 4 小时
            '15m': {'lines': 16, 'desc': '15 分钟 K 线'},   # 4 小时
            '30m': {'lines': 8, 'desc': '30 分钟 K 线'},    # 4 小时
            '60m': {'lines': 4, 'desc': '60 分钟 K 线'},    # 4 小时
            'd': {'lines': 60, 'desc': '日线'},             # 60 天
        }
    
    def fetch_realtime_quote(self, symbol: str) -> Dict:
        """获取实时行情（增强版）"""
        code = self._format_symbol(symbol)
        url = f"{self.base_url}/q={code}"
        
        try:
            resp = self.session.get(url, timeout=5)
            resp.encoding = 'gbk'
            data = resp.text.strip()
            
            if not data or '="' not in data:
                return {}
            
            # 解析行情数据
            parts = data.split('~')
            if len(parts) < 50:
                return {}
            
            quote = {
                'symbol': symbol,
                'name': parts[1],
                'current_price': float(parts[3]) if parts[3] else 0,
                'open': float(parts[5]) if parts[5] else 0,
                'high': float(parts[33]) if parts[33] else 0,
                'low': float(parts[34]) if parts[34] else 0,
                'prev_close': float(parts[4]) if parts[4] else 0,
                'volume': float(parts[6]) if parts[6] else 0,
                'turnover': float(parts[37]) if parts[37] else 0,
                'bid1': float(parts[9]) if parts[9] else 0,
                'bid1_vol': float(parts[10]) if parts[10] else 0,
                'ask1': float(parts[11]) if parts[11] else 0,
                'ask1_vol': float(parts[12]) if parts[12] else 0,
                'bid2': float(parts[13]) if parts[13] else 0,
                'bid2_vol': float(parts[14]) if parts[14] else 0,
                'ask2': float(parts[15]) if parts[15] else 0,
                'ask2_vol': float(parts[16]) if parts[16] else 0,
                'bid3': float(parts[17]) if parts[17] else 0,
                'bid3_vol': float(parts[18]) if parts[18] else 0,
                'ask3': float(parts[19]) if parts[19] else 0,
                'ask3_vol': float(parts[20]) if parts[20] else 0,
                'bid4': float(parts[21]) if parts[21] else 0,
                'bid4_vol': float(parts[22]) if parts[22] else 0,
                'ask4': float(parts[23]) if parts[23] else 0,
                'ask4_vol': float(parts[24]) if parts[24] else 0,
                'bid5': float(parts[25]) if parts[25] else 0,
                'bid5_vol': float(parts[26]) if parts[26] else 0,
                'ask5': float(parts[27]) if parts[27] else 0,
                'ask5_vol': float(parts[28]) if parts[28] else 0,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            }
            
            # 计算额外字段
            quote['change'] = quote['current_price'] - quote['prev_close']
            quote['change_pct'] = (quote['change'] / quote['prev_close'] * 100) if quote['prev_close'] else 0
            quote['avg_price'] = quote['turnover'] / quote['volume'] if quote['volume'] else 0
            quote['spread'] = quote['ask1'] - quote['bid1']
            quote['spread_pct'] = (quote['spread'] / quote['current_price'] * 100) if quote['current_price'] else 0
            
            return quote
            
        except Exception as e:
            print(f"获取实时行情失败 {symbol}: {e}")
            return {}
    
    def fetch_kline(self, symbol: str, period: str = '1m', lines: int = 60) -> List[Dict]:
        """获取 K 线数据（增强版）
        
        Args:
            symbol: 股票代码
            period: 时间周期 (1m, 5m, 15m, 30m, 60m, d)
            lines: 获取条数
        """
        code = self._format_symbol(symbol)
        
        # 腾讯 K 线 API
        url = f"{self.base_url}/q={code}&t=line&pt=1d&i={period}"
        
        try:
            resp = self.session.get(url, timeout=10)
            resp.encoding = 'gbk'
            data = resp.text.strip()
            
            if not data or '="' not in data:
                return []
            
            # 解析 K 线数据
            kline_data = data.split('"')[1] if '"' in data else ''
            klines = []
            
            for line in kline_data.split('\\n'):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) >= 7:
                    klines.append({
                        'datetime': parts[0],
                        'open': float(parts[1]),
                        'close': float(parts[2]),
                        'high': float(parts[3]),
                        'low': float(parts[4]),
                        'volume': float(parts[5]),
                        'turnover': float(parts[6]) if len(parts) > 6 else 0,
                    })
            
            return klines[-lines:] if len(klines) > lines else klines
            
        except Exception as e:
            print(f"获取 K 线失败 {symbol} {period}: {e}")
            return []
    
    def fetch_multi_period_kline(self, symbol: str) -> Dict[str, List[Dict]]:
        """获取多时间周期 K 线数据
        
        Returns:
            Dict[period, klines]
        """
        result = {}
        
        for period in ['1m', '5m', '15m', 'd']:
            klines = self.fetch_kline(symbol, period)
            if klines:
                result[period] = klines
        
        return result
    
    def fetch_batch_quotes(self, symbols: List[str]) -> List[Dict]:
        """批量获取行情"""
        results = []
        
        for symbol in symbols:
            quote = self.fetch_realtime_quote(symbol)
            if quote:
                results.append(quote)
            time.sleep(0.1)  # 避免请求过快
        
        return results
    
    def _format_symbol(self, symbol: str) -> str:
        """格式化股票代码"""
        symbol = symbol.upper().replace('.', '').replace('_', '')
        
        if symbol.startswith('SH') or symbol.startswith('SZ'):
            return symbol
        elif symbol.startswith('6') or symbol.startswith('9'):
            return f'sh{symbol}'
        elif symbol.startswith('0') or symbol.startswith('3'):
            return f'sz{symbol}'
        elif symbol.startswith('HK'):
            return f'hk{symbol[2:]}'
        elif symbol.startswith('GB_'):
            return f'gb_{symbol[3:].lower()}'
        else:
            return f'sh{symbol}'
    
    def fetch_index_data(self, index_code: str = 'sh000001') -> Dict:
        """获取大盘指数数据"""
        return self.fetch_realtime_quote(index_code)
    
    def fetch_sector_data(self, sector_name: str) -> List[Dict]:
        """获取板块成分股数据（简化版）"""
        # 实际实现需要接入板块数据 API
        return []


if __name__ == '__main__':
    fetcher = EnhancedDataFetcher()
    
    # 测试多周期数据
    print("=== 测试多周期 K 线 ===")
    data = fetcher.fetch_multi_period_kline('sh600519')
    for period, klines in data.items():
        print(f"{period}: {len(klines)} 条")
        if klines:
            print(f"  最新：{klines[-1]}")
    
    # 测试实时行情
    print("\n=== 测试实时行情 ===")
    quote = fetcher.fetch_realtime_quote('sh600519')
    print(json.dumps(quote, indent=2, ensure_ascii=False))
