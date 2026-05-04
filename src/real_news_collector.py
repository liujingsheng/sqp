#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实新闻采集器 - 使用 web_search/web_fetch 获取个股新闻
"""

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict
import subprocess


class RealNewsCollector:
    """使用命令行工具采集真实财经新闻"""
    
    def __init__(self, cache_dir: Path = None):
        self.cache_dir = cache_dir or Path(__file__).parent.parent / "cache"
        self.cache_dir.mkdir(exist_ok=True)
    
    def search_news(self, keyword: str, count: int = 10) -> List[Dict]:
        """
        使用 web_search 搜索新闻
        
        Args:
            keyword: 搜索关键词（如"贵州茅台 新闻"）
            count: 结果数量
            
        Returns:
            新闻列表
        """
        try:
            # 调用 openclaw web_search
            cmd = [
                'openclaw', 'web_search',
                '--query', f'{keyword} 最新新闻 2026',
                '--count', str(min(count, 10))
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                # 解析搜索结果（简化处理）
                lines = result.stdout.strip().split('\n')
                news_list = []
                for line in lines:
                    if line.strip() and 'http' in line:
                        news_list.append({
                            'title': line.split('http')[0].strip(),
                            'url': 'http' + line.split('http')[1].split()[0] if 'http' in line else '',
                            'source': 'web_search',
                            'publish_time': datetime.now().isoformat(),
                            'collected_at': datetime.now().isoformat()
                        })
                return news_list[:count]
            
        except Exception as e:
            print(f"⚠️  web_search 失败：{e}")
        
        return []
    
    def fetch_news_content(self, url: str) -> str:
        """
        使用 web_fetch 获取新闻内容
        
        Args:
            url: 新闻 URL
            
        Returns:
            新闻内容
        """
        try:
            cmd = ['openclaw', 'web_fetch', '--url', url, '--extractMode', 'text']
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            return result.stdout.strip() if result.returncode == 0 else ""
        except Exception as e:
            print(f"⚠️  web_fetch 失败：{e}")
            return ""
    
    def collect_stock_news(self, symbol: str, stock_name: str, days: int = 7) -> List[Dict]:
        """
        采集个股相关新闻
        
        Args:
            symbol: 股票代码
            stock_name: 股票名称
            days: 天数
            
        Returns:
            新闻列表
        """
        cache_file = self.cache_dir / f"{symbol}_real_news.json"
        
        # 检查缓存（6 小时）
        if cache_file.exists():
            cached_time = datetime.fromtimestamp(cache_file.stat().st_mtime)
            if datetime.now() - cached_time < timedelta(hours=6):
                with open(cache_file, encoding='utf-8') as f:
                    cached = json.load(f)
                    print(f"📰 使用缓存新闻：{len(cached)} 条")
                    return cached
        
        print(f"🔍 搜索 {stock_name} 相关新闻...")
        
        # 搜索关键词组合
        keywords = [
            f"{stock_name} 公告",
            f"{stock_name} 业绩",
            f"{stock_name} 研报",
            f"{stock_name} 新闻",
        ]
        
        all_news = []
        for kw in keywords:
            news = self.search_news(kw, count=5)
            all_news.extend(news)
        
        # 去重（按 URL）
        seen_urls = set()
        unique_news = []
        for n in all_news:
            url = n.get('url', '')
            if url and url not in seen_urls:
                seen_urls.add(url)
                n['symbol'] = symbol
                n['stock_name'] = stock_name
                unique_news.append(n)
        
        print(f"✅ 采集到 {len(unique_news)} 条相关新闻")
        
        # 缓存
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(unique_news, f, ensure_ascii=False, indent=2)
        
        return unique_news


def test_collector():
    """测试新闻采集"""
    collector = RealNewsCollector()
    
    # 测试贵州茅台
    news = collector.collect_stock_news('600519.SH', '贵州茅台', days=7)
    
    print(f"\n贵州茅台新闻：{len(news)} 条")
    for n in news[:5]:
        print(f"  - {n.get('title', '无标题')[:60]}")
        print(f"    {n.get('url', '无链接')}")


if __name__ == '__main__':
    test_collector()
