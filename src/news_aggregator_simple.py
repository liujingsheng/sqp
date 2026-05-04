#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简易新闻聚合器 v4 - AKShare 东方财富 + RSS 聚合
"""

import feedparser
import json
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict
from pathlib import Path


class SimpleNewsAggregator:
    """基于 AKShare + RSS 的简易新闻聚合器"""
    
    def __init__(self):
        self.cache_dir = Path(__file__).parent.parent / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # RSS 源 - 已验证可用
        self.feeds = [
            {
                "name": "36 氪",
                "url": "https://36kr.com/feed",
                "keywords": ["科技", "创业", "投资", "AI", "芯片", "股票", "上市", "融资", "财经"]
            },
            {
                "name": "财联社",
                "url": "https://www.cls.cn/feed",
                "keywords": ["股票", "财经", "A 股", "市场", "涨停", "跌停", "公告", "银行", "保险"]
            },
            {
                "name": "界面财经",
                "url": "https://www.jiemian.com/rss/finance.xml",
                "keywords": ["财经", "金融", "股市", "银行", "保险", "证券", "基金"]
            }
        ]
    
    def aggregate(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """获取股票相关新闻"""
        cache_file = self.cache_dir / f"{stock_code.replace('.', '_')}_news_{days}d.json"
        cached_news = self._load_cache(cache_file, max_age_hours=12)
        if cached_news:
            print(f"📰 使用缓存的 {len(cached_news)} 条新闻 ({stock_name})")
            return cached_news
        
        print(f"\n📰 开始获取 {stock_name} ({stock_code}) 的新闻...")
        
        all_news = []
        
        # 1. 优先获取东方财富个股新闻（最相关）
        akshare_news = self._fetch_akshare_news(stock_code, stock_name)
        if akshare_news:
            all_news.extend(akshare_news)
            print(f"  ✓ 东方财富：{len(akshare_news)} 条个股新闻")
        
        # 2. 补充 RSS 通用财经新闻
        for feed_info in self.feeds:
            try:
                feed = feedparser.parse(feed_info['url'])
                count = 0
                
                for entry in feed.entries[:50]:  # 每个源最多检查 50 条
                    title = entry.get('title', '')
                    
                    # 检查相关性
                    is_relevant = (
                        stock_name in title or
                        stock_code.split('.')[0] in title or
                        any(kw in title for kw in feed_info['keywords'])
                    )
                    
                    if is_relevant:
                        published = entry.get('published', '')
                        if not published:
                            published = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        
                        all_news.append({
                            "title": title[:200],
                            "content": entry.get('summary', title)[:500],
                            "source": feed_info['name'],
                            "url": entry.get('link', ''),
                            "publish_time": published,
                            "sentiment": "neutral"
                        })
                        count += 1
                        
                        if count >= 10:  # 每个源最多 10 条
                            break
                
                if count > 0:
                    print(f"  ✓ {feed_info['name']}: {count} 条相关新闻")
                
            except Exception as e:
                print(f"  ✗ {feed_info['name']} 失败：{e}")
        
        # 去重
        seen_titles = set()
        unique_news = []
        for news in all_news:
            if news['title'] not in seen_titles:
                seen_titles.add(news['title'])
                unique_news.append(news)
        
        # 限制数量（优先保留东方财富新闻）
        if len(unique_news) > 30:
            unique_news = unique_news[:30]
        
        # 保存缓存
        self._save_cache(cache_file, unique_news)
        
        print(f"✅ 共获取 {len(unique_news)} 条唯一新闻")
        return unique_news
    
    def _fetch_akshare_news(self, stock_code: str, stock_name: str) -> List[Dict]:
        """使用 AKShare 获取东方财富个股新闻"""
        try:
            # 必须在导入 akshare 之前设置，避免 pyarrow 正则表达式错误
            import pandas as pd
            pd.set_option('mode.string_storage', 'python')
            
            import akshare as ak
            
            # 提取股票代码（去掉 .SH/.SZ 后缀）
            symbol = stock_code.split('.')[0]
            
            news_df = ak.stock_news_em(symbol=symbol)
            
            if news_df.empty:
                return []
            
            news_list = []
            for _, row in news_df.iterrows():
                news_list.append({
                    "title": row['新闻标题'][:200],
                    "content": row['新闻内容'][:500],
                    "source": row['文章来源'],
                    "url": row['新闻链接'],
                    "publish_time": row['发布时间'],
                    "sentiment": "neutral"
                })
            
            return news_list
            
        except Exception as e:
            print(f"  ✗ 东方财富新闻失败：{type(e).__name__}: {e}")
            return []
    
    def _load_cache(self, cache_file: Path, max_age_hours: int = 12) -> List[Dict]:
        """加载缓存"""
        if not cache_file.exists():
            return []
        
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            cached_time = datetime.fromisoformat(data.get("cached_at", ""))
            if datetime.now() - cached_time > timedelta(hours=max_age_hours):
                return []
            
            return data.get("news", [])
        except Exception:
            return []
    
    def _save_cache(self, cache_file: Path, news: List[Dict]):
        """保存缓存"""
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "cached_at": datetime.now().isoformat(),
                    "news": news
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"缓存保存失败：{e}")


# 测试
if __name__ == "__main__":
    aggregator = SimpleNewsAggregator()
    
    # 测试贵州茅台
    news = aggregator.aggregate("600519.SH", "贵州茅台", days=7)
    
    print(f"\n📊 贵州茅台新闻摘要:")
    for i, n in enumerate(news[:5], 1):
        print(f"  {i}. {n['title']} ({n['source']})")
