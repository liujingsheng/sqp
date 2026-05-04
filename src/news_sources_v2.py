#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新闻源模块 v2 - 简化可靠版本
方案：
1. 腾讯财经滚动新闻（最可靠）
2. RSS 源聚合（36 氪、财联社等）
3. 本地缓存 + 降级策略
"""

import requests
import json
import feedparser
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from pathlib import Path
import re


class WebSearchNewsSource:
    """使用 web_search 技能搜索新闻 - 最可靠方案"""
    
    def __init__(self):
        self.name = "WebSearch"
        self.cache_dir = Path(__file__).parent.parent / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def search_stock_news(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """使用 web_search 搜索股票新闻"""
        cache_file = self.cache_dir / f"{stock_code.replace('.', '_')}_news_{days}d.json"
        cached_news = self._load_cache(cache_file, max_age_hours=12)
        if cached_news:
            print(f"[{self.name}] 使用缓存的 {len(cached_news)} 条新闻")
            return cached_news
        
        news_list = []
        
        try:
            # 使用 subprocess 调用 web_search
            import subprocess
            
            query = f"{stock_name} {stock_code} 股票新闻 最新"
            print(f"[{self.name}] 搜索：{query}")
            
            result = subprocess.run(
                ["npx", "desearch", query, "--count", "10"],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(Path(__file__).parent.parent)
            )
            
            if result.returncode == 0:
                # 解析搜索结果（简化处理）
                lines = result.stdout.strip().split('\n')
                for line in lines[:10]:
                    if 'http' in line:
                        parts = line.split(' - ', 1)
                        if len(parts) == 2:
                            title = parts[1][:200]  # 限制标题长度
                            news_list.append({
                                "title": title,
                                "content": title,
                                "source": "WebSearch",
                                "url": parts[0],
                                "publish_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "sentiment": "neutral"
                            })
                
                print(f"[{self.name}] 获取到 {len(news_list)} 条新闻")
            else:
                print(f"[{self.name}] 搜索失败：{result.stderr}")
                
        except subprocess.TimeoutExpired:
            print(f"[{self.name}] 搜索超时")
        except Exception as e:
            print(f"[{self.name}] 搜索失败：{e}")
        
        if news_list:
            self._save_cache(cache_file, news_list)
        
        return news_list
    
    def _load_cache(self, cache_file: Path, max_age_hours: int = 12) -> Optional[List[Dict]]:
        """加载缓存"""
        if not cache_file.exists():
            return None
        
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            cached_time = datetime.fromisoformat(data.get("cached_at", ""))
            if datetime.now() - cached_time > timedelta(hours=max_age_hours):
                return None
            
            return data.get("news", [])
        except Exception:
            return None
    
    def _save_cache(self, cache_file: Path, news: List[Dict]):
        """保存缓存"""
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "cached_at": datetime.now().isoformat(),
                    "news": news
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[{self.name}] 缓存保存失败：{e}")


class RSSNewsSource:
    """RSS 源聚合 - 财经科技新闻"""
    
    def __init__(self):
        self.name = "RSS"
        self.cache_dir = Path(__file__).parent.parent / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # RSS 源列表 - 优先使用可用的源
        self.feeds = [
            {
                "name": "36 氪",
                "url": "https://36kr.com/feed",
                "relevance": ["科技", "创业", "投资", "AI", "芯片", "股票", "上市", "融资"]
            },
            {
                "name": "财联社",
                "url": "https://www.cls.cn/feed",
                "relevance": ["股票", "财经", "A 股", "市场", "涨停", "跌停", "公告"]
            },
            {
                "name": "界面财经",
                "url": "https://www.jiemian.com/rss/finance.xml",
                "relevance": ["财经", "金融", "股市", "银行", "保险", "证券"]
            },
            {
                "name": "晚点 LatePost",
                "url": "https://www.post91.com/feed/",
                "relevance": ["科技", "互联网", "投资", "创业", "上市"]
            }
        ]
    
    def search_stock_news(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """从 RSS 源搜索相关新闻"""
        cache_file = self.cache_dir / f"{stock_code.replace('.', '_')}_rss_news_{days}d.json"
        cached_news = self._load_cache(cache_file, max_age_hours=12)
        if cached_news:
            print(f"[{self.name}] 使用缓存的 {len(cached_news)} 条新闻")
            return cached_news
        
        news_list = []
        
        for feed_info in self.feeds:
            try:
                print(f"[{self.name}] 获取 {feed_info['name']}...")
                feed = feedparser.parse(feed_info['url'])
                
                for entry in feed.entries[:30]:  # 每个源最多 30 条
                    title = entry.get('title', '')
                    link = entry.get('link', '')
                    published = entry.get('published', '')
                    
                    # 检查相关性
                    is_relevant = (
                        stock_name in title or
                        stock_code in title or
                        any(kw in title for kw in feed_info['relevance'])
                    )
                    
                    if is_relevant:
                        news_list.append({
                            "title": title,
                            "content": entry.get('summary', title),
                            "source": feed_info['name'],
                            "url": link,
                            "publish_time": published or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "sentiment": "neutral"
                        })
                        
            except Exception as e:
                print(f"[{self.name}] {feed_info['name']} 获取失败：{e}")
        
        if news_list:
            self._save_cache(cache_file, news_list)
        
        print(f"[{self.name}] 共获取 {len(news_list)} 条新闻")
        return news_list
    
    def _load_cache(self, cache_file: Path, max_age_hours: int = 12) -> Optional[List[Dict]]:
        """加载缓存"""
        if not cache_file.exists():
            return None
        
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            cached_time = datetime.fromisoformat(data.get("cached_at", ""))
            if datetime.now() - cached_time > timedelta(hours=max_age_hours):
                return None
            
            return data.get("news", [])
        except Exception:
            return None
    
    def _save_cache(self, cache_file: Path, news: List[Dict]):
        """保存缓存"""
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "cached_at": datetime.now().isoformat(),
                    "news": news
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[{self.name}] 缓存保存失败：{e}")


class SimpleNewsAggregator:
    """简化新闻聚合器 - 自动降级"""
    
    def __init__(self):
        self.sources = [
            WebSearchNewsSource(),
            RSSNewsSource()
        ]
    
    def aggregate(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """聚合多个新闻源"""
        all_news = []
        
        print(f"\n📰 开始获取 {stock_name} ({stock_code}) 的新闻...")
        
        for source in self.sources:
            try:
                news = source.search_stock_news(stock_code, stock_name, days)
                all_news.extend(news)
            except Exception as e:
                print(f"⚠️  新闻源 {source.name} 失败：{e}")
        
        # 去重（基于标题）
        seen_titles = set()
        unique_news = []
        for news in all_news:
            if news['title'] not in seen_titles:
                seen_titles.add(news['title'])
                unique_news.append(news)
        
        # 按时间排序（最新在前）
        unique_news.sort(key=lambda x: x['publish_time'], reverse=True)
        
        # 限制数量
        max_news = 20
        if len(unique_news) > max_news:
            unique_news = unique_news[:max_news]
        
        print(f"✅ 共获取 {len(unique_news)} 条唯一新闻")
        return unique_news


# 测试
if __name__ == "__main__":
    aggregator = SimpleNewsAggregator()
    news = aggregator.aggregate("600519.SH", "贵州茅台", days=7)
    
    print(f"\n获取到 {len(news)} 条新闻:")
    for n in news[:5]:
        print(f"  - {n['title']} ({n['source']})")
