#!/usr/bin/env python3
"""
实时行情查询模块
支持 A 股/港股/美股 实时行情
使用 akshare (可靠) + 备用 API
"""

import akshare as ak
import time
from datetime import datetime
from typing import Dict, List, Optional


class RealtimeQuote:
    """实时行情查询"""
    
    def __init__(self):
        pass
        
    def get_quote(self, symbol: str) -> Optional[Dict]:
        """
        获取单只股票实时行情
        
        Args:
            symbol: 股票代码 (600519.SH, 00700.HK, AAPL)
        
        Returns:
            行情字典或 None
        """
        symbol = symbol.upper()
        
        # A 股/港股 → akshare
        if '.SH' in symbol or '.SZ' in symbol or '.HK' in symbol:
            return self._get_akshare_quote(symbol)
        # 美股 → akshare
        else:
            return self._get_akshare_us_quote(symbol)
    
    def _get_akshare_quote(self, symbol: str) -> Optional[Dict]:
        """akshare A 股/港股实时行情"""
        try:
            # 转换代码格式
            code = symbol.replace('.SH', '').replace('.SZ', '').lower()
            if '.HK' in symbol:
                code = symbol.replace('.HK', '').lower()
            
            # 获取实时行情
            df = ak.stock_zh_a_spot_em()
            
            # 查找对应股票
            if symbol.replace('.SH', '').replace('.SZ', '') in df['代码'].values:
                row = df[df['代码'] == symbol.replace('.SH', '').replace('.SZ', '')].iloc[0]
                
                current_price = float(row['最新价'])
                prev_close = float(row['昨收'])
                open_price = float(row['今开'])
                high = float(row['最高'])
                low = float(row['最低'])
                volume = float(row['成交量']) * 100  # 手→股
                amount = float(row['成交额'])
                
                change = current_price - prev_close
                change_pct = float(row['涨跌幅'])
                
                return {
                    'symbol': symbol,
                    'name': row['名称'],
                    'price': current_price,
                    'open': open_price,
                    'prev_close': prev_close,
                    'high': high,
                    'low': low,
                    'change': change,
                    'change_pct': change_pct,
                    'volume': volume,
                    'amount': amount,
                    'timestamp': datetime.now(),
                    'market': 'A',
                }
            else:
                return None
            
        except Exception as e:
            print(f"❌ akshare 行情获取失败 {symbol}: {e}")
            return None
    
    def _get_akshare_us_quote(self, symbol: str) -> Optional[Dict]:
        """akshare 美股实时行情"""
        try:
            # 获取美股实时行情
            df = ak.stock_us_spot_em()
            
            if symbol in df['代码'].values:
                row = df[df['代码'] == symbol].iloc[0]
                
                current_price = float(row['最新价'])
                prev_close = float(row['昨收'])
                open_price = float(row['今开'])
                high = float(row['最高'])
                low = float(row['最低'])
                volume = float(row['成交量'])
                change_pct = float(row['涨跌幅'])
                
                change = current_price - prev_close
                
                return {
                    'symbol': symbol,
                    'name': row['名称'],
                    'price': current_price,
                    'open': open_price,
                    'prev_close': prev_close,
                    'high': high,
                    'low': low,
                    'change': change,
                    'change_pct': change_pct,
                    'volume': volume,
                    'timestamp': datetime.now(),
                    'market': 'US',
                }
            else:
                return None
            
        except Exception as e:
            print(f"❌ akshare 美股行情获取失败 {symbol}: {e}")
            return None
    
    def get_quotes_batch(self, symbols: List[str]) -> List[Dict]:
        """批量获取行情"""
        results = []
        for symbol in symbols:
            quote = self.get_quote(symbol)
            if quote:
                results.append(quote)
            time.sleep(0.1)  # 避免请求过快
        return results
    
    def print_quote(self, symbol: str):
        """打印格式化行情"""
        quote = self.get_quote(symbol)
        if not quote:
            print(f"❌ 无法获取 {symbol} 行情")
            return
        
        print(f"\n{'='*60}")
        print(f"📈 {quote['symbol']} - {quote['name']}")
        print(f"{'='*60}")
        
        # 价格信息
        print(f"\n💰 实时价格：¥{quote['price']:.2f}")
        print(f"   涨跌：{quote['change']:+.2f} ({quote['change_pct']:+.2f}%)")
        
        print(f"\n📊 今日行情:")
        print(f"   开盘：{quote['open']:.2f}")
        print(f"   昨收：{quote['prev_close']:.2f}")
        print(f"   最高：{quote['high']:.2f}")
        print(f"   最低：{quote['low']:.2f}")
        
        print(f"\n📈 成交:")
        print(f"   成交量：{quote['volume']:,.0f} 手")
        if 'amount' in quote:
            print(f"   成交额：{quote['amount']/10000:.2f} 万")
        
        # 买卖盘
        if 'bids' in quote and quote['bids']:
            print(f"\n📋 买盘:")
            for i, bid in enumerate(quote['bids'][:3], 1):
                print(f"   买{i}: {bid['price']:.2f} × {bid['volume']}")
        
        if 'asks' in quote and quote['asks']:
            print(f"\n📋 卖盘:")
            for i, ask in enumerate(quote['asks'][:3], 1):
                print(f"   卖{i}: {ask['price']:.2f} × {ask['volume']}")
        
        print(f"\n⏰ 时间：{quote['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"🌏 市场：{'A 股' if quote.get('market') == 'A' else '港股' if quote.get('market') == 'HK' else '美股'}")
        print(f"{'='*60}")


def test_realtime():
    """测试实时行情"""
    print("🚀 实时行情测试")
    print("=" * 60)
    
    quote = RealtimeQuote()
    
    # 测试股票池
    test_stocks = [
        '600519.SH',  # 贵州茅台
        '000858.SZ',  # 五粮液
        '601318.SH',  # 中国平安
        '00700.HK',   # 腾讯控股
    ]
    
    for symbol in test_stocks:
        try:
            quote.print_quote(symbol)
            time.sleep(0.5)
        except Exception as e:
            print(f"❌ {symbol} 测试失败：{e}")


if __name__ == '__main__':
    test_realtime()
