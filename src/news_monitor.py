"""
新闻监控模块
支持扫描、摘要、情绪分析
"""

import feedparser
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from pathlib import Path
import json


class NewsMonitor:
    """新闻监控器"""
    
    # 新闻源配置
    SOURCES = {
        'solidot': {
            'name': 'Solidot',
            'url': 'https://www.solidot.org/index.rss',
            'category': '科技'
        },
        'ithome': {
            'name': 'IT 之家',
            'url': 'https://www.ithome.com/rss/',
            'category': '科技'
        },
        'sspai': {
            'name': '少数派',
            'url': 'https://sspai.com/feed',
            'category': '数码'
        },
        'ruanyifeng': {
            'name': '阮一峰博客',
            'url': 'http://www.ruanyifeng.com/blog/atom.xml',
            'category': '技术'
        }
    }
    
    def __init__(self, cache_dir: str = None, base_dir: Path = None):
        """
        初始化新闻监控器
        
        Args:
            cache_dir: 缓存目录
            base_dir: 基础目录，默认为技能目录
        """
        if base_dir is None:
            base_dir = Path(__file__).parent.parent
        self.cache_dir = Path(cache_dir) if cache_dir else base_dir / 'data' / 'news_cache'
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / 'news_cache.json'
    
    def scan_sources(self, sources: List[str], hours: int = 24) -> List[Dict]:
        """
        扫描新闻源
        
        Args:
            sources: 新闻源列表 ['solidot', 'ithome', ...]
            hours: 时间范围（小时）
        
        Returns:
            新闻列表
        """
        all_news = []
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        for source_id in sources:
            if source_id not in self.SOURCES:
                continue
            
            source = self.SOURCES[source_id]
            try:
                feed = feedparser.parse(source['url'])
                
                for entry in feed.entries[:20]:  # 每个源最多 20 条
                    published = self._parse_date(entry.published)
                    if published and published > cutoff_time:
                        all_news.append({
                            'title': entry.title,
                            'link': entry.link,
                            'source': source['name'],
                            'category': source['category'],
                            'published': published.isoformat(),
                            'summary': entry.get('summary', '')[:200]
                        })
            except Exception as e:
                print(f"扫描 {source['name']} 失败：{e}")
        
        # 按时间排序
        all_news.sort(key=lambda x: x['published'], reverse=True)
        
        # 缓存结果
        self._save_cache(all_news)
        
        return all_news
    
    def generate_summary(self, limit: int = 10) -> str:
        """
        生成新闻摘要
        
        Args:
            limit: 最多返回的新闻数量
        
        Returns:
            摘要文本
        """
        news = self._load_cache()
        
        if not news:
            return "暂无新闻数据，请先运行 scan"
        
        summary = f"📰 新闻摘要 ({len(news)} 条)\n\n"
        
        # 按类别分组
        by_category = {}
        for item in news[:limit]:
            cat = item['category']
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(item)
        
        for category, items in by_category.items():
            summary += f"**{category}**\n"
            for i, item in enumerate(items, 1):
                summary += f"{i}. {item['title']}\n"
            summary += "\n"
        
        return summary
    
    def analyze_sentiment(self) -> Dict:
        """
        分析新闻情绪
        
        Returns:
            情绪分析结果
        """
        news = self._load_cache()
        
        if not news:
            return {
                'overall': '中性',
                'positive': 33.3,
                'neutral': 33.4,
                'negative': 33.3
            }
        
        # 简单关键词分析
        positive_words = ['增长', '上涨', '突破', '利好', '创新', '成功', '发布']
        negative_words = ['下跌', '下滑', '风险', '警告', '失败', '亏损', '问题']
        
        positive_count = 0
        negative_count = 0
        
        for item in news:
            text = item['title'] + ' ' + item.get('summary', '')
            for word in positive_words:
                if word in text:
                    positive_count += 1
                    break
            for word in negative_words:
                if word in text:
                    negative_count += 1
                    break
        
        total = len(news)
        positive_pct = (positive_count / total) * 100
        negative_pct = (negative_count / total) * 100
        neutral_pct = 100 - positive_pct - negative_pct
        
        if positive_pct > negative_pct + 20:
            overall = '正面'
        elif negative_pct > positive_pct + 20:
            overall = '负面'
        else:
            overall = '中性'
        
        return {
            'overall': overall,
            'positive': positive_pct,
            'neutral': neutral_pct,
            'negative': negative_pct,
            'analyzed_count': total
        }
    
    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """解析日期字符串"""
        formats = [
            '%a, %d %b %Y %H:%M:%S %z',
            '%Y-%m-%dT%H:%M:%S%z',
            '%Y-%m-%d %H:%M:%S'
        ]
        
        for fmt in formats:
            try:
                dt = datetime.strptime(date_str, fmt)
                # 转换为无时区时间以便比较
                if dt.tzinfo is not None:
                    dt = dt.replace(tzinfo=None)
                return dt
            except:
                continue
        
        try:
            dt = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
            if dt.tzinfo is not None:
                dt = dt.replace(tzinfo=None)
            return dt
        except:
            return None
    
    def _save_cache(self, news: List[Dict]):
        """保存缓存"""
        with open(self.cache_file, 'w', encoding='utf-8') as f:
            json.dump({
                'timestamp': datetime.now().isoformat(),
                'news': news
            }, f, ensure_ascii=False, indent=2)
    
    def _load_cache(self) -> List[Dict]:
        """加载缓存"""
        if not self.cache_file.exists():
            return []
        
        try:
            with open(self.cache_file) as f:
                data = json.load(f)
                return data.get('news', [])
        except:
            return []
