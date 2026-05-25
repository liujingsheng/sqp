"""
腾讯财经数据接口 - 稳定的 A 股数据源
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


def get_stock_realtime(symbol: str) -> Optional[dict]:
    """
    获取 A 股实时行情（腾讯财经）
    
    Args:
        symbol: 股票代码，如 '600519.SH'
        
    Returns:
        实时行情字典
    """
    # 转换股票代码格式
    if '.' in symbol:
        code, exchange = symbol.split('.')
        if exchange == 'SH':
            tencent_symbol = f'sh{code}'
        elif exchange == 'SZ':
            tencent_symbol = f'sz{code}'
        else:
            tencent_symbol = symbol
    else:
        tencent_symbol = symbol
    
    url = f'http://qt.gtimg.cn/q={tencent_symbol}'
    
    try:
        # 禁用代理，避免 SOCKS 代理干扰
        response = requests.get(url, timeout=5, proxies={})
        if response.status_code != 200:
            return None
        
        data = response.content.decode('gbk')
        lines = data.split('\n')[0].split('~')
        
        if len(lines) < 50:
            return None
        
        return {
            'symbol': symbol,
            'name': lines[1],
            'current': float(lines[3]),
            'prev_close': float(lines[4]),
            'open': float(lines[5]),
            'high': float(lines[33]) if lines[33] else 0,
            'low': float(lines[34]) if lines[34] else 0,
            'volume': int(lines[6]),
            'turnover': float(lines[37]) if lines[37] else 0,
            'market_cap': float(lines[45]) if lines[45] else 0,
            'pe_ratio': float(lines[39]) if lines[39] else 0,
            'timestamp': datetime.now()
        }
    except Exception as e:
        print(f"获取实时行情失败：{e}")
        return None


def get_stock_kline(symbol: str, days: int = 30, ktype: str = 'D') -> Optional[pd.DataFrame]:
    """
    获取 A 股/港股 K 线数据（腾讯财经）
    
    Args:
        symbol: 股票代码（如 600519.SH, 01088.HK）
        days: 天数
        ktype: K 线类型 D=日 K, W=周 K, M=月 K
        
    Returns:
        DataFrame with columns: date, open, high, low, close, volume
    """
    # 转换股票代码格式
    if '.' in symbol:
        code, exchange = symbol.split('.')
        if exchange == 'SH':
            tencent_symbol = f'sh{code}'
        elif exchange == 'SZ':
            tencent_symbol = f'sz{code}'
        elif exchange.upper() == 'HK':
            # 港股格式：hk + 5位数字（如01088→hk01088）
            tencent_symbol = f'hk{code.zfill(5)}'
        else:
            tencent_symbol = symbol
    else:
        tencent_symbol = symbol
    
    # 腾讯财经日 K 线 API
    # 注意：腾讯 API 返回的数据格式较为复杂，这里简化处理
    url = f'http://data.gtimg.cn/flashdata/hushen/minute/{tencent_symbol}.js?maxage=110&interval=1d'
    
    try:
        # 禁用代理，避免 SOCKS 代理干扰
        response = requests.get(url, timeout=10, proxies={})
        if response.status_code != 200:
            return None
        
        data = response.content.decode('gbk')
        
        # 解析腾讯 K 线数据
        # 格式：每行包含日期、开盘、收盘、最高、最低、成交量
        lines = data.split('\n')
        kline_data = []
        
        for line in lines[1:]:  # 跳过第一行
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) >= 6:
                try:
                    date_str = parts[0]
                    date = datetime.strptime(date_str, '%Y%m%d')
                    open_price = float(parts[1])
                    high = float(parts[2])
                    low = float(parts[3])
                    close = float(parts[4])
                    volume = int(float(parts[5]) * 100)  # 腾讯返回的是手，转换为股
                    
                    kline_data.append({
                        'date': date,
                        'open': open_price,
                        'high': high,
                        'low': low,
                        'close': close,
                        'volume': volume
                    })
                except (ValueError, IndexError):
                    continue
        
        if not kline_data:
            return None
        
        df = pd.DataFrame(kline_data)
        df = df.sort_values('date', ascending=True)
        df = df.tail(days)
        
        return df.reset_index(drop=True)
    except Exception as e:
        print(f"获取 K 线数据失败：{e}")
        return None


def get_stock_kline_hk(symbol: str, days: int = 60) -> Optional[pd.DataFrame]:
    """
    获取港股历史 K 线数据（东方财富 API）
    
    参数:
        symbol: 股票代码，如 00700.HK
        days: 获取天数
    
    返回:
        DataFrame with columns: date, open, high, low, close, volume
    """
    try:
        # 转换代码格式：00700.HK → 116.00700 (东方财富港股 secid 格式)
        if symbol.endswith('.HK'):
            hk_code = symbol.replace('.HK', '').zfill(5)  # 补齐 5 位
            secid = f'116.{hk_code}'
        else:
            hk_code = symbol.zfill(5)
            secid = f'116.{hk_code}'
        
        url = f'http://push2his.eastmoney.com/api/qt/stock/kline/gets?secid={secid}&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f58&klt=101&fqt=1&beg=0&end=20991231'
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        
        if not data.get('data') or not data['data'].get('klines'):
            print(f"[东方财富港股] 无数据返回")
            return None
        
        klines = data['data']['klines']
        
        # 解析 K 线数据
        # 格式："2024-01-02,400.00,410.00,395.00,405.00,1234567,123456789.00,..."
        result = []
        for line in klines[-days:]:  # 取最近 days 天
            parts = line.split(',')
            date_str = parts[0]
            date = datetime.strptime(date_str, '%Y-%m-%d')
            open_price = float(parts[1])
            high = float(parts[2])
            low = float(parts[3])
            close = float(parts[4])
            volume = int(float(parts[5]))
            
            result.append({
                'date': date,
                'open': open_price,
                'high': high,
                'low': low,
                'close': close,
                'volume': volume
            })
        
        if not result:
            return None
        
        df = pd.DataFrame(result)
        df = df.sort_values('date', ascending=True)
        
        return df.reset_index(drop=True)
    except Exception as e:
        print(f"[东方财富港股] 获取 K 线数据失败：{e}")
        return None


if __name__ == '__main__':
    # 测试
    print("=== 测试腾讯财经数据接口 ===\n")
    
    # 测试实时行情
    realtime = get_stock_realtime('600519.SH')
    if realtime:
        print(f"贵州茅台 (600519.SH)")
        print(f"最新价：{realtime['current']:.2f}")
        print(f"涨跌幅：{((realtime['current'] - realtime['prev_close']) / realtime['prev_close'] * 100):.2f}%")
        print(f"成交量：{realtime['volume']} 手")
        print()
    
    # 测试 K 线数据
    kline = get_stock_kline('600519.SH', days=10)
    if kline is not None:
        print("最近 10 日 K 线:")
        print(kline[['date', 'open', 'high', 'low', 'close']].to_string())
        print(f"\n最新收盘价：{kline['close'].iloc[-1]:.2f} 元")
    
    # 测试港股 K 线
    print("\n=== 测试港股数据 ===")
    hk_kline = get_stock_kline_hk('00700.HK', days=10)
    if hk_kline is not None:
        print("腾讯控股 (00700.HK) 最近 10 日 K 线:")
        print(hk_kline[['date', 'open', 'high', 'low', 'close']].to_string())
        print(f"\n最新收盘价：{hk_kline['close'].iloc[-1]:.2f} 港元")
