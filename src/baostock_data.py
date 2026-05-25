#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baostock 数据源模块 - 免费历史K线数据
官网: http://baostock.com/
优势: 无需token、数据稳定、支持复权

增强版: 使用 core.baostock_fetcher 提供更强大的功能
"""

import baostock as bs
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, List, Dict
import logging
import sys
from pathlib import Path

# 添加 core 目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'core'))

logger = logging.getLogger(__name__)

# 尝试导入增强版 fetcher
try:
    from baostock_fetcher import BaostockFetcher, get_stock_data as _get_stock_data
    ENHANCED_MODE = True
except ImportError:
    ENHANCED_MODE = False
    logger.warning("增强版 baostock_fetcher 不可用，使用基础版本")


def get_stock_history_baostock(symbol: str, days: int = 730, use_cache: bool = True) -> Optional[pd.DataFrame]:
    """
    获取股票历史数据（Baostock）
    
    Args:
        symbol: 股票代码，如 301308.SZ 或 600519.SH
        days: 获取天数
        use_cache: 是否使用缓存（增强模式）
    
    Returns:
        DataFrame with columns: date, open, high, low, close, volume
    """
    # 增强模式：使用新的 fetcher
    if ENHANCED_MODE:
        try:
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=days+200)).strftime('%Y-%m-%d')
            
            df = _get_stock_data(
                symbol, 
                start_date=start_date,
                end_date=end_date,
                adjustflag="2",  # 前复权
                use_cache=use_cache
            )
            
            if df is not None and len(df) > 0:
                # 只保留最近 days 天
                if len(df) > days:
                    df = df.tail(days)
                
                # 重命名列（保持统一格式）
                df = df.rename(columns={
                    'turn': 'turnover',
                    'pctChg': 'change_pct'
                })
                
                logger.info(f"Baostock(增强)获取{symbol}数据成功: {len(df)}条")
                return df[['date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'turnover', 'change_pct']]
        except Exception as e:
            logger.error(f"增强模式失败，回退到基础模式: {e}")
    
    # 基础模式（原始实现）
    try:
        # 标准化代码格式为 Baostock 格式：sh.600000 或 sz.000001
        if '.' in symbol:
            code, market = symbol.split('.')
            # Baostock 需要小写市场代码
            market_lower = market.lower()
            bs_symbol = f"{market_lower}.{code}"
        else:
            # 如果没有后缀，根据代码判断
            code = symbol
            if symbol.startswith('6') or symbol.startswith('688'):
                bs_symbol = f"sh.{code}"
            else:
                bs_symbol = f"sz.{code}"
        
        # 计算日期范围
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=days+200)).strftime('%Y-%m-%d')  # 多取一些，避免交易日缺失
        
        # 登录Baostock
        lg = bs.login()
        if lg.error_code != '0':
            logger.error(f"Baostock登录失败: {lg.error_msg}")
            return None
        
        # 查询历史K线数据
        rs = bs.query_history_k_data_plus(
            bs_symbol,
            "date,code,open,high,low,close,volume,amount,turn,pctChg",
            start_date=start_date,
            end_date=end_date,
            frequency="d",  # 日线
            adjustflag="2"  # 前复权: 1=后复权, 2=前复权, 3=不复权
        )
        
        if rs.error_code != '0':
            logger.error(f"Baostock查询失败: {rs.error_msg}")
            bs.logout()
            return None
        
        # 转换为DataFrame
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())
        
        bs.logout()
        
        if not data_list:
            logger.warning(f"Baostock未获取到数据: {symbol}")
            return None
        
        df = pd.DataFrame(data_list, columns=rs.fields)
        
        # 数据清洗和类型转换
        df['date'] = pd.to_datetime(df['date'])
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'turn', 'pctChg']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 过滤异常值
        df = df.dropna(subset=['open', 'high', 'low', 'close'])
        
        # 只保留最近days天
        df = df.sort_values('date').reset_index(drop=True)
        if len(df) > days:
            df = df.tail(days)
        
        # 重命名列（保持统一格式）
        df = df.rename(columns={
            'turn': 'turnover',
            'pctChg': 'change_pct'
        })
        
        logger.info(f"Baostock获取{symbol}数据成功: {len(df)}条")
        return df[['date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'turnover', 'change_pct']]
        
    except Exception as e:
        logger.error(f"Baostock获取{symbol}数据异常: {e}")
        try:
            bs.logout()
        except:
            pass
        return None


def get_multiple_stocks_baostock(symbols: List[str], days: int = 730) -> Dict[str, pd.DataFrame]:
    """
    批量获取多只股票历史数据
    
    Args:
        symbols: 股票代码列表
        days: 获取天数
    
    Returns:
        Dict {symbol: DataFrame}
    """
    results = {}
    for symbol in symbols:
        df = get_stock_history_baostock(symbol, days)
        if df is not None:
            results[symbol] = df
    return results


def get_stock_info_baostock(symbol: str) -> Optional[Dict]:
    """
    获取股票基本信息
    
    Args:
        symbol: 股票代码
    
    Returns:
        股票信息字典
    """
    try:
        code = symbol.split('.')[0] if '.' in symbol else symbol
        
        lg = bs.login()
        if lg.error_code != '0':
            return None
        
        # 查询股票基本信息
        rs = bs.query_stock_basic(code)
        if rs.error_code != '0':
            bs.logout()
            return None
        
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())
        
        bs.logout()
        
        if not data_list:
            return None
        
        # 返回第一条记录
        info = dict(zip(rs.fields, data_list[0]))
        return {
            'code': info.get('code'),
            'name': info.get('code_name'),
            'ipo_date': info.get('ipoDate'),
            'out_date': info.get('outDate'),
            'type': info.get('type'),
            'status': info.get('status')
        }
        
    except Exception as e:
        logger.error(f"Baostock获取股票信息异常: {e}")
        return None


if __name__ == '__main__':
    # 测试
    import sys
    sys.path.insert(0, '/Users/liujingsheng/.openclaw/workspace/skills/stock-quant-predict')
    
    # 测试获取江波龙数据
    print("测试 Baostock 数据获取...")
    df = get_stock_history_baostock('301308.SZ', days=100)
    if df is not None:
        print(f"✅ 成功获取 {len(df)} 条数据")
        print(df.tail())
    else:
        print("❌ 获取数据失败")
