#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据加载模块 - 使用真实股票数据
整合腾讯财经 API 获取实时行情
"""

import sys
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from real_time_data import RealTimeDataFetcher


class DataLoader:
    """数据加载器 - 使用真实数据源"""

    def __init__(self, source: str = 'akshare', cache_dir: Optional[str] = None):
        """
        初始化数据加载器

        Args:
            source: 数据源 (akshare, yfinance, tencent, sina)
            cache_dir: 缓存目录路径
        """
        self.fetcher = RealTimeDataFetcher()
        self.source = source
        self.data_dir = PROJECT_ROOT / "data"
        self.data_dir.mkdir(exist_ok=True)
        self.cache_dir = Path(cache_dir) if cache_dir else PROJECT_ROOT / "cache"
        self.cache_dir.mkdir(exist_ok=True)
        self._canonical_dir = self.data_dir / 'canonical'
        self._canonical_dir.mkdir(exist_ok=True)

    def _canonical_path(self, symbol: str) -> Path:
        """每只股票唯一的规范缓存路径"""
        code = symbol.replace('.', '_').upper()
        return self._canonical_dir / f'{code}.pkl'

    def incremental_update(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        增量更新：只拉取缓存最新日期之后的数据，合并后保存。
        首次调用时全量拉取。

        Returns:
            DataFrame，失败返回 None
        """
        cache_path = self._canonical_path(symbol)
        existing = None
        last_date = None

        # 1. 加载已有缓存
        if cache_path.exists():
            try:
                existing = pd.read_pickle(cache_path)
                if existing is not None and not existing.empty:
                    existing['date'] = pd.to_datetime(existing['date'])
                    last_date = existing['date'].max()
            except Exception:
                pass

        # 2. 如果没有缓存或缓存空，全量拉取
        if existing is None or existing.empty:
            print(f'[DataLoader] {symbol} 无规范缓存，全量拉取...')
            df = self._fetch_full(symbol, days=360)
            if df is not None and not df.empty:
                df.to_pickle(cache_path)
                print(f'[DataLoader] 已缓存 {symbol} → {cache_path.name} ({len(df)} 条)')
            return df

        # 3. 判断是否需要增量
        today = datetime.now()
        days_since = (today - last_date).days if last_date else 999
        # 今天数据通常收盘后才更新，所以允许1天延迟
        if days_since <= 1:
            print(f'[DataLoader] {symbol} 缓存最新 ({last_date.strftime("%Y-%m-%d")}, {len(existing)} 条)')
            return existing

        # 4. 增量拉取
        print(f'[DataLoader] {symbol} 缓存滞后 {days_since} 天 (最新{last_date.strftime("%Y-%m-%d")})，增量更新...')
        new_df = self._fetch_full(symbol, days=days_since + 5)  # 多拉几天确保覆盖
        if new_df is None or new_df.empty:
            return existing

        new_df['date'] = pd.to_datetime(new_df['date'])
        new_data = new_df[new_df['date'] > last_date]

        if new_data.empty:
            # 无新数据，更新时间戳
            cache_path.touch()
            return existing

        # 5. 合并去重
        merged = pd.concat([existing, new_data], ignore_index=True)
        merged['date'] = pd.to_datetime(merged['date'])
        merged = merged.drop_duplicates(subset=['date'], keep='last').sort_values('date').reset_index(drop=True)
        merged.to_pickle(cache_path)
        print(f'[DataLoader] {symbol} 增量更新完成: +{len(new_data)} 条 → {len(merged)} 条总 ({merged["date"].iloc[0].strftime("%Y-%m-%d")} ~ {merged["date"].iloc[-1].strftime("%Y-%m-%d")})')
        return merged

    def _fetch_full(self, symbol: str, days: int) -> Optional[pd.DataFrame]:
        """全量拉取（复用现有 load_price_data 的拉取逻辑，但不读写旧缓存）"""
        # 使用临时文件路径避免覆盖规范缓存
        old_cache_file = self.data_dir / f"{symbol.replace('.', '_')}_price_{days}d.pkl"
        # 强制跳过24h缓存检查，直接拉取
        return self._fetch_from_apis(symbol, days)

    def _fetch_from_apis(self, symbol: str, days: int) -> Optional[pd.DataFrame]:
        """原始 API 拉取逻辑（从 load_price_data 提取）"""
        # 标准化
        normalized_symbol = symbol.upper().strip()
        if normalized_symbol.startswith('SZ') or normalized_symbol.startswith('SH'):
            code = normalized_symbol[2:]
            market = normalized_symbol[:2]
            normalized_symbol = f"{code}.{market}"
        elif '.' not in normalized_symbol:
            if normalized_symbol.startswith('60') or normalized_symbol.startswith('688'):
                normalized_symbol = f"{normalized_symbol}.SH"
            elif normalized_symbol.startswith('00') or normalized_symbol.startswith('30'):
                normalized_symbol = f"{normalized_symbol}.SZ"
        if '.' in normalized_symbol:
            code, market = normalized_symbol.split('.')
            normalized_symbol = f"{code}.{market.upper()}"

        df = None

        # 新浪
        if normalized_symbol.endswith('.SH') or normalized_symbol.endswith('.SZ'):
            try:
                from sina_data import get_stock_history_sina
                df = get_stock_history_sina(normalized_symbol, days=days)
            except Exception as e:
                print(f'[DataLoader] 新浪 API 失败：{e}')

        # Baostock 回退
        if df is None or df.empty or len(df) < 60:
            try:
                from baostock_data import get_stock_history_baostock
                df = get_stock_history_baostock(normalized_symbol, days=days)
            except Exception as e:
                print(f'[DataLoader] Baostock 失败：{e}')

        # akshare 回退
        if df is None or df.empty or len(df) < 60:
            try:
                import akshare as ak
                code = normalized_symbol.split('.')[0]
                market = 'sh' if normalized_symbol.endswith('.SH') else 'sz'
                ak_df = ak.stock_zh_a_hist(symbol=f'{market}{code}', period='daily', adjust='qfq')
                if ak_df is not None and not ak_df.empty:
                    ak_df = ak_df.rename(columns={'日期':'date','开盘':'open','最高':'high','最低':'low','收盘':'close','成交量':'volume'})
                    ak_df['date'] = pd.to_datetime(ak_df['date'])
                    ak_df = ak_df.sort_values('date').reset_index(drop=True)
                    if len(ak_df) > days:
                        ak_df = ak_df.tail(days)
                    df = ak_df
            except Exception as e:
                print(f'[DataLoader] akshare 失败：{e}')

        return df if df is not None and not df.empty else None

    def cleanup_old_cache(self):
        """删除旧格式的缓存文件（{symbol}_price_{days}d.pkl）"""
        removed = 0
        for f in self.data_dir.glob('*_price_*d.*'):
            f.unlink()
            removed += 1
        for f in self.data_dir.glob('*_backtest_results.json'):
            f.unlink()
            removed += 1
        print(f'[DataLoader] 清理 {removed} 个旧缓存文件')
        return removed
    
    def get_real_time_price(self, symbol: str) -> Optional[float]:
        """获取实时价格（返回单一价格值）"""
        data = self.fetcher.get_real_time_quote(symbol)
        if data:
            return data.get('current_price', 0)
        return None
    
    def get_realtime_price(self, symbol: str) -> Optional[Dict]:
        """
        获取实时股价（返回完整字典，兼容 closing_prediction.py）
        
        Returns:
            Dict with keys: current, change_pct, change, open, high, low, close
        """
        data = self.fetcher.get_real_time_quote(symbol)
        if data:
            return {
                'current': data.get('current_price', 0),
                'change_pct': data.get('change_percent', 0),
                'change': data.get('change', 0),
                'open': data.get('open_price', 0),
                'high': data.get('high', 0),
                'low': data.get('low', 0),
                'close': data.get('close_price', 0),
                'volume': data.get('volume', 0),
                'name': data.get('name', ''),
            }
        return None
    
    def get_multiple_real_time_prices(self, symbols: List[str]) -> Dict[str, float]:
        """批量获取实时价格"""
        data = self.fetcher.get_multiple_real_time_quotes(symbols)
        return {code: d.get('current_price', 0) for code, d in data.items()}
    
    def load_price_data(self, symbol: str, days: int = 360, force_refresh: bool = False) -> Optional[pd.DataFrame]:
        """
        加载股票价格数据 — 优先增量更新，失败时回退到旧缓存+API拉取

        Args:
            symbol: 股票代码 (如 600519.SH)
            days: 需要的数据天数
            force_refresh: 是否强制刷新
        """
        # 1. 尝试增量更新
        if not force_refresh:
            df = self.incremental_update(symbol)
            if df is not None and len(df) >= days * 0.8:
                if len(df) > days:
                    df = df.tail(days)
                return df

        # 2. 回退：旧缓存
        cache_file = self.data_dir / f"{symbol.replace('.', '_')}_price_{days}d.pkl"
        if not force_refresh and cache_file.exists():
            try:
                stat = cache_file.stat()
                age_hours = (datetime.now().timestamp() - stat.st_mtime) / 3600
                if age_hours < 24:
                    df = pd.read_pickle(cache_file)
                    if len(df) >= days * 0.8:
                        print(f"[DataLoader] 从旧缓存加载 {symbol} ({len(df)} 条)")
                        return df
            except Exception:
                pass

        # 3. 全量拉取
        print(f"[DataLoader] 获取 {symbol} 历史 K 线数据 ({days} 天)...")
        df = self._fetch_from_apis(symbol, days)
        
        # 策略 2: 港股使用腾讯财经（如果支持）
        if df is None or len(df) == 0:
            if symbol.endswith('.HK'):
                try:
                    from src.tencent_data import get_stock_kline_hk
                    df = get_stock_kline_hk(symbol, days=days)
                    if df is not None and len(df) > 0:
                        print(f"[DataLoader] 成功获取 {symbol} 历史数据 (腾讯财经港股，{len(df)} 条)")
                except Exception as e:
                    print(f"[DataLoader] 腾讯财经港股 API 失败：{e}")
        
        # 策略 3: 港股/美股使用 yfinance（带重试）
        if df is None or len(df) == 0:
            if symbol.endswith('.HK') or symbol.endswith('.US'):
                max_retries = 3
                for attempt in range(max_retries):
                    try:
                        import yfinance as yf
                        ticker_symbol = symbol.replace('.HK', '.HK').replace('.US', '')
                        ticker = yf.Ticker(ticker_symbol)
                        hist = ticker.history(period=f"{days}d")
                        
                        if len(hist) > 0:
                            df = pd.DataFrame({
                                'date': hist.index,
                                'open': hist['Open'].values,
                                'high': hist['High'].values,
                                'low': hist['Low'].values,
                                'close': hist['Close'].values,
                                'volume': hist['Volume'].values
                            })
                            df['date'] = pd.to_datetime(df['date'])
                            print(f"[DataLoader] 成功获取 {symbol} 历史数据 (yfinance, {len(df)} 条)")
                            break
                    except Exception as e:
                        print(f"[DataLoader] yfinance 尝试 {attempt+1}/{max_retries} 失败：{e}")
                        if attempt < max_retries - 1:
                            import time
                            time.sleep(2 ** attempt)  # 指数退避
        
        # 策略 3: 备用 - 只获取实时数据（单日）
        if df is None or len(df) == 0:
            print(f"[DataLoader] 获取 {symbol} 历史数据失败，使用实时数据备用...")
            quote_data = self.fetcher.get_real_time_quote(symbol)
            if not quote_data:
                print(f"[DataLoader] 获取 {symbol} 实时数据也失败")
                return None
            
            df = pd.DataFrame([{
                'date': datetime.now().strftime('%Y-%m-%d'),
                'open': quote_data.get('open_price', quote_data['current_price']),
                'high': quote_data.get('high', quote_data['current_price']),
                'low': quote_data.get('low', quote_data['current_price']),
                'close': quote_data['current_price'],
                'volume': quote_data.get('volume', 0)
            }])
            df['date'] = pd.to_datetime(df['date'])
            print(f"[DataLoader] 使用实时数据备用 ({len(df)} 条)")
        
        # 保存到规范缓存
        if df is not None and not df.empty:
            df.to_pickle(self._canonical_path(symbol))
            print(f"[DataLoader] 已缓存 {symbol} 到规范路径 ({len(df)} 条)")

        return df
    
    def load_news(self, symbol: str, days: int = 7, stock_name: str = None) -> List[Dict]:
        """加载新闻 — 从 NewsAggregator 抓取并缓存"""
        code = symbol.replace('.SH', '').replace('.SZ', '').replace('.HK', '')
        cache_file = self.cache_dir / 'news_cache' / f'{code}_{datetime.now().strftime("%Y%m%d")}.json'

        # 尝试今日缓存
        if cache_file.exists():
            try:
                with open(cache_file) as f:
                    cached = json.load(f)
                news = cached.get('news', [])
                if news:
                    return news
            except Exception:
                pass

        # 抓取新闻
        try:
            from news_aggregator import NewsAggregator
            agg = NewsAggregator(cache_dir=str(self.cache_dir / 'news_cache'))
            raw = agg.fetch_all(stock_name or symbol, code)
            # 合并所有新闻来源
            news_list = []
            for key in ['announcements', 'stock_news', 'industry_news', 'macro_news']:
                for item in raw.get(key, []):
                    news_list.append({
                        'title': item.get('title', ''),
                        'content': item.get('content', item.get('summary', '')),
                        'date': item.get('date', str(datetime.now().date())),
                        'source': item.get('source', key),
                        'type': key,
                    })
            # 缓存
            if news_list:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_file, 'w') as f:
                    json.dump({'news': news_list, 'fetch_time': datetime.now().isoformat()},
                             f, ensure_ascii=False, default=str)
            return news_list
        except Exception as e:
            return []
    
    def get_stock_info(self, symbol: str) -> Optional[Dict]:
        """获取股票基本信息"""
        data = self.fetcher.get_real_time_quote(symbol)
        if data:
            return {
                'code': symbol,
                'name': data.get('name', ''),
                'current_price': data.get('current_price', 0),
                'change': data.get('change', 0),
                'change_percent': data.get('change_percent', 0),
                'open': data.get('open_price', 0),
                'high': data.get('high', 0),
                'low': data.get('low', 0),
                'close': data.get('close_price', 0),
                'volume': data.get('volume', 0),
                'timestamp': data.get('timestamp', ''),
            }
        return None


if __name__ == "__main__":
    # 测试数据加载器
    loader = DataLoader()
    
    test_stocks = [
        "600519.SH",  # 贵州茅台
        "00700.HK",   # 腾讯控股
    ]
    
    print("=" * 60)
    print("数据加载器测试 - 真实数据")
    print("=" * 60)
    
    for symbol in test_stocks:
        print(f"\n【{symbol}】")
        
        # 测试实时价格
        price = loader.get_real_time_price(symbol)
        print(f"  实时价格：{price}")
        
        # 测试股票信息
        info = loader.get_stock_info(symbol)
        if info:
            print(f"  名称：{info['name']}")
            print(f"  涨跌幅：{info['change_percent']:.2f}%")
        
        # 测试价格数据
        df = loader.load_price_data(symbol, days=30)
        if df is not None:
            print(f"  价格数据：{len(df)} 条记录")
            print(df.head())
        
        # 测试新闻
        news = loader.load_news(symbol, days=7)
        print(f"  新闻数量：{len(news)} 条")
        if news:
            for n in news[:3]:
                print(f"    - {n.get('title', 'N/A')[:50]}")
    
    print("\n" + "=" * 60)
