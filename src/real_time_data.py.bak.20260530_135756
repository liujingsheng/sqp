#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实股票数据获取模块
使用腾讯财经 API 获取 A 股/港股实时行情
"""

import requests
import re
import json
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path


class TencentStockData:
    """腾讯财经股票数据获取"""
    
    def __init__(self):
        self.base_url = "http://qt.gtimg.cn/q="
        self.hk_base_url = "http://qt.gtimg.cn/q=hk"
        self.timeout = 10
    
    def _get_market_prefix(self, code: str) -> str:
        """根据股票代码获取市场前缀"""
        code = code.split('.')[0] if '.' in code else code
        
        if code.startswith('60') or code.startswith('688'):
            return 'sh'
        elif code.startswith('00') or code.startswith('30'):
            return 'sz'
        else:
            return 'sh'  # 默认
    
    def _parse_a_share_data(self, content: str) -> Optional[Dict]:
        """解析 A 股数据"""
        # 格式：v_sh600519="1~贵州茅台~600519~1416.02~1401.18~1400.00~..."
        match = re.search(r'v_(sh|sz)\d+="([^"]+)"', content)
        if not match:
            return None
        
        data_str = match.group(2)
        fields = data_str.split('~')
        
        if len(fields) < 35:
            return None
        
        try:
            # 根据实际字段分析:
            # 3: 当前价，4: 昨收，5: 今开，6: 成交量 (手), 7: 成交额
            # 31: 涨跌额，32: 涨跌幅，33: 最高，34: 最低
            return {
                "status": fields[0],  # 1 表示正常交易
                "name": fields[1],
                "code": fields[2],
                "current_price": float(fields[3]),  # 当前价
                "close_price": float(fields[4]),    # 昨收
                "open_price": float(fields[5]),     # 今开
                "volume": int(float(fields[6])) if fields[6] else 0,  # 成交量（手）
                "amount": float(fields[7]) if fields[7] else 0,       # 成交额
                "high": float(fields[33]) if len(fields) > 33 and fields[33] else float(fields[3]),  # 最高
                "low": float(fields[34]) if len(fields) > 34 and fields[34] else float(fields[3]),   # 最低
                "bid_price": float(fields[9]) if len(fields) > 9 and fields[9] else 0,  # 买一价
                "bid_volume": int(float(fields[10])) if len(fields) > 10 and fields[10] else 0,  # 买一量
                "ask_price": float(fields[11]) if len(fields) > 11 and fields[11] else 0,  # 卖一价
                "ask_volume": int(float(fields[12])) if len(fields) > 12 and fields[12] else 0,  # 卖一量
                "change": float(fields[31]) if len(fields) > 31 and fields[31] else 0,  # 涨跌额
                "change_percent": float(fields[32]) if len(fields) > 32 and fields[32] else 0,  # 涨跌幅
                "timestamp": fields[30] if len(fields) > 30 and fields[30] else datetime.now().strftime("%Y%m%d%H%M%S"),
            }
        except (ValueError, IndexError) as e:
            print(f"解析 A 股数据失败：{e}")
            return None
    
    def _parse_hk_data(self, content: str, code: str) -> Optional[Dict]:
        """解析港股数据"""
        # 港股数据格式：v_hk00700="100~腾讯控股~00700~494.000~495.600~491.200~..."
        match = re.search(r'v_hk\d+="([^"]+)"', content)
        if not match:
            return None
        
        data_str = match.group(1)
        fields = data_str.split('~')
        
        if len(fields) < 35:
            return None
        
        try:
            # 根据实际字段分析:
            # 1: 名称，2: 代码，3: 当前价，4: 今开，5: 昨收
            # 31: 涨跌额，32: 涨跌幅，33:52 周最高，34:52 周最低
            return {
                "name": fields[1] if len(fields) > 1 else code,
                "code": code,
                "current_price": float(fields[3]) if fields[3] else 0,
                "open_price": float(fields[4]) if fields[4] else 0,
                "close_price": float(fields[5]) if fields[5] else 0,
                "high": float(fields[33]) if len(fields) > 33 and fields[33] else float(fields[3]),
                "low": float(fields[34]) if len(fields) > 34 and fields[34] else float(fields[3]),
                "change": float(fields[31]) if len(fields) > 31 and fields[31] else 0,
                "change_percent": float(fields[32]) if len(fields) > 32 and fields[32] else 0,
                "timestamp": fields[30] if len(fields) > 30 and fields[30] else datetime.now().strftime("%Y%m%d%H%M%S"),
                "volume": int(float(fields[6])) if len(fields) > 6 and fields[6] else 0,
                "amount": float(fields[37]) if len(fields) > 37 and fields[37] else 0,
            }
        except (ValueError, IndexError) as e:
            print(f"解析港股数据失败：{e}")
            return None
    
    def get_stock_quote(self, code: str) -> Optional[Dict]:
        """获取单只股票实时行情"""
        # 处理代码格式
        if '.' in code:
            symbol = code.split('.')[0]
            market = code.split('.')[1]
            if market == 'HK':
                url = f"{self.hk_base_url}{symbol}"
            else:
                prefix = self._get_market_prefix(symbol)
                url = f"{self.base_url}{prefix}{symbol}"
        else:
            prefix = self._get_market_prefix(code)
            url = f"{self.base_url}{prefix}{code}"
        
        try:
            response = requests.get(url, timeout=self.timeout)
            if response.status_code == 200:
                content = response.content.decode('gbk')
                if '.HK' in code or 'hk' in url:
                    return self._parse_hk_data(content, code)
                else:
                    return self._parse_a_share_data(content)
        except requests.Timeout:
            print(f"[Tencent] 获取 {code} 数据超时")
        except Exception as e:
            print(f"[Tencent] 获取 {code} 数据失败：{e}")
        
        return None
    
    def get_multiple_quotes(self, codes: List[str]) -> Dict[str, Dict]:
        """批量获取多只股票行情"""
        # 构建查询 URL
        a_shares = []
        hk_shares = []
        
        for code in codes:
            if '.' in code:
                symbol = code.split('.')[0]
                market = code.split('.')[1]
                if market == 'HK':
                    hk_shares.append(symbol)
                else:
                    prefix = self._get_market_prefix(symbol)
                    a_shares.append(f"{prefix}{symbol}")
            else:
                prefix = self._get_market_prefix(code)
                a_shares.append(f"{prefix}{code}")
        
        results = {}
        
        # 获取 A 股数据
        if a_shares:
            url = self.base_url + ','.join(a_shares)
            try:
                response = requests.get(url, timeout=self.timeout)
                if response.status_code == 200:
                    content = response.content.decode('gbk')
                    for line in content.split('\n'):
                        if line.strip():
                            data = self._parse_a_share_data(line)
                            if data:
                                results[data['code']] = data
            except Exception as e:
                print(f"[Tencent] 批量获取 A 股数据失败：{e}")
        
        # 获取港股数据
        for hk_code in hk_shares:
            data = self.get_stock_quote(f"{hk_code}.HK")
            if data:
                results[hk_code] = data
        
        return results


class RealTimeDataFetcher:
    """真实数据获取器 - 整合多个数据源"""
    
    def __init__(self):
        self.tencent = TencentStockData()
        self.cache_dir = Path(__file__).parent.parent / "data"
        self.cache_dir.mkdir(exist_ok=True)
    
    def get_real_time_quote(self, code: str) -> Optional[Dict]:
        """获取实时行情（优先腾讯 API）"""
        return self.tencent.get_stock_quote(code)
    
    def get_multiple_real_time_quotes(self, codes: List[str]) -> Dict[str, Dict]:
        """批量获取实时行情"""
        return self.tencent.get_multiple_quotes(codes)
    
    def save_to_cache(self, data: Dict, filename: str):
        """保存数据到缓存"""
        cache_file = self.cache_dir / filename
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[Cache] 数据已保存到 {cache_file}")
    
    def load_from_cache(self, filename: str, max_age_minutes: int = 30) -> Optional[Dict]:
        """从缓存加载数据"""
        cache_file = self.cache_dir / filename
        if not cache_file.exists():
            return None
        
        try:
            stat = cache_file.stat()
            age_minutes = (datetime.now().timestamp() - stat.st_mtime) / 60
            
            if age_minutes > max_age_minutes:
                print(f"[Cache] 缓存已过期 ({age_minutes:.1f} 分钟)")
                return None
            
            with open(cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"[Cache] 加载缓存失败：{e}")
            return None


if __name__ == "__main__":
    # 测试真实数据获取
    fetcher = RealTimeDataFetcher()
    
    # 测试股票池
    test_stocks = [
        "600519.SH",  # 贵州茅台
        "000858.SZ",  # 五粮液
        "601318.SH",  # 中国平安
        "600036.SH",  # 招商银行
        "00700.HK",   # 腾讯控股
        "09988.HK",   # 阿里巴巴
    ]
    
    print("=" * 60)
    print("真实股票数据获取测试")
    print("=" * 60)
    
    for code in test_stocks:
        print(f"\n获取 {code} 数据...")
        data = fetcher.get_real_time_quote(code)
        
        if data:
            print(f"  名称：{data.get('name', 'N/A')}")
            print(f"  当前价：{data.get('current_price', 0):.2f}")
            print(f"  涨跌：{data.get('change', 0):.2f} ({data.get('change_percent', 0):.2f}%)")
            print(f"  今开：{data.get('open_price', 0):.2f}")
            print(f"  最高：{data.get('high', 0):.2f}")
            print(f"  最低：{data.get('low', 0):.2f}")
            print(f"  昨收：{data.get('close_price', 0):.2f}")
            
            # 保存到缓存
            cache_name = f"{code.replace('.', '_')}_quote.json"
            fetcher.save_to_cache(data, cache_name)
        else:
            print(f"  ❌ 获取失败")
    
    print("\n" + "=" * 60)
    print("批量获取测试...")
    print("=" * 60)
    
    batch_data = fetcher.get_multiple_real_time_quotes(test_stocks)
    print(f"成功获取 {len(batch_data)} 只股票数据")
    
    for code, data in batch_data.items():
        print(f"  {code}: {data.get('name', 'N/A')} - {data.get('current_price', 0):.2f}")
