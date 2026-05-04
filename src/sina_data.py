"""
新浪财经数据接口 - A 股历史 K 线数据
"""

import requests
import pandas as pd
from datetime import datetime
from typing import Optional


def get_stock_history_sina(symbol: str, days: int = 60) -> Optional[pd.DataFrame]:
    """
    获取 A 股历史 K 线数据（新浪财经）
    
    Args:
        symbol: 股票代码，如 '600519.SH'
        days: 历史天数
        
    Returns:
        DataFrame with columns: date, open, high, low, close, volume
    """
    # 转换股票代码格式：600519.SH -> sh600519
    if '.' in symbol:
        code, exchange = symbol.split('.')
        if exchange == 'SH':
            sina_symbol = f'sh{code}'
        elif exchange == 'SZ':
            sina_symbol = f'sz{code}'
        else:
            sina_symbol = symbol
    else:
        sina_symbol = symbol
    
    # 新浪财经历史数据 API
    url = f'http://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData?symbol={sina_symbol}&scale=240&ma=no&datalen={days}'
    
    try:
        # 禁用代理，避免 SOCKS 代理干扰
        response = requests.get(url, timeout=10, proxies={})
        if response.status_code != 200:
            print(f"请求失败：{response.status_code}")
            return None
        
        data = response.json()
        
        if not data or not isinstance(data, list):
            print("数据格式异常")
            return None
        
        # 解析数据
        kline_data = []
        for item in data:
            try:
                # 新浪 JSON 格式：{"day":"2024-01-15","open":"123.45",...}
                date = datetime.strptime(item['day'], '%Y-%m-%d')
                open_price = float(item['open'])
                high = float(item['high'])
                low = float(item['low'])
                close = float(item['close'])
                volume = float(item['volume']) * 100  # 手转股
                
                kline_data.append({
                    'date': date,
                    'open': open_price,
                    'high': high,
                    'low': low,
                    'close': close,
                    'volume': int(volume)
                })
            except (ValueError, IndexError, KeyError) as e:
                continue
        
        if not kline_data:
            return None
        
        df = pd.DataFrame(kline_data)
        df = df.sort_values('date', ascending=True)
        
        return df.reset_index(drop=True)
    except Exception as e:
        print(f"获取历史数据失败：{e}")
        return None


def get_stock_realtime_sina(symbol: str) -> Optional[dict]:
    """
    获取 A 股实时行情（新浪财经）
    
    Args:
        symbol: 股票代码
        
    Returns:
        实时行情字典
    """
    if '.' in symbol:
        code, exchange = symbol.split('.')
        if exchange == 'SH':
            sina_symbol = f'sh{code}'
        elif exchange == 'SZ':
            sina_symbol = f'sz{code}'
        else:
            sina_symbol = symbol
    else:
        sina_symbol = symbol
    
    url = f'http://hq.sinajs.cn/rn={int(datetime.now().timestamp())}&list={sina_symbol}'
    
    try:
        # 禁用代理，避免 SOCKS 代理干扰
        response = requests.get(url, timeout=5, proxies={})
        if response.status_code != 200:
            return None
        
        # 解析新浪实时数据
        # 格式：var hq_str_sh600519="贵州茅台，1410.27,1407.33,..."
        data = response.content.decode('gbk')
        parts = data.split('"')
        
        if len(parts) < 2:
            return None
        
        fields = parts[1].split(',')
        
        if len(fields) < 32:
            return None
        
        return {
            'symbol': symbol,
            'name': fields[0],
            'current': float(fields[3]),
            'prev_close': float(fields[2]),
            'open': float(fields[1]),
            'high': float(fields[4]),
            'low': float(fields[5]),
            'volume': float(fields[8]) * 100,  # 手转股
            'turnover': float(fields[9]),
            'timestamp': datetime.now()
        }
    except Exception as e:
        print(f"获取实时行情失败：{e}")
        return None


if __name__ == '__main__':
    print("=== 测试新浪财经数据接口 ===\n")
    
    # 测试实时行情
    realtime = get_stock_realtime_sina('600519.SH')
    if realtime:
        print(f"贵州茅台 (600519.SH)")
        print(f"最新价：{realtime['current']:.2f}")
        print(f"昨收：{realtime['prev_close']:.2f}")
        print(f"涨跌幅：{((realtime['current'] - realtime['prev_close']) / realtime['prev_close'] * 100):.2f}%")
        print()
    
    # 测试历史数据
    kline = get_stock_history_sina('600519.SH', days=30)
    if kline is not None and len(kline) > 0:
        print(f"✓ 成功获取 {len(kline)} 条历史数据")
        print("\n最近 5 个交易日:")
        print(kline[['date', 'open', 'high', 'low', 'close']].tail(5).to_string())
        print(f"\n最新收盘价：{kline['close'].iloc[-1]:.2f} 元")
    else:
        print("✗ 历史数据获取失败")
