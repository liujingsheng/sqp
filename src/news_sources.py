#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新闻源模块 - 真实新闻源
方案：使用 DuckDuckGo API 直接搜索新闻，缓存到本地
"""

import requests
import json
import subprocess
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from pathlib import Path
import sys
import os

# 添加 web_search 工具路径
sys.path.insert(0, '/opt/homebrew/lib/node_modules/openclaw/tools')


class NewsSource:
    """新闻源基类"""
    
    def __init__(self, name: str):
        self.name = name
        self.workspace = Path(__file__).parent.parent
        self.cache_dir = self.workspace / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def search_stock_news(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """搜索股票新闻"""
        raise NotImplementedError
    
    def _load_cache(self, cache_file: Path, max_age_hours: int = 12) -> Optional[List[Dict]]:
        """加载缓存"""
        if not cache_file.exists():
            return None
        
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 检查缓存时间
            cached_time = datetime.fromisoformat(data.get("cached_at", ""))
            if datetime.now() - cached_time > timedelta(hours=max_age_hours):
                return None
            
            return data.get("news", [])
        except Exception as e:
            print(f"[{self.name}] 缓存加载失败：{e}")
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


class SinaNewsSource(NewsSource):
    """使用新浪财经滚动新闻"""
    
    def __init__(self):
        super().__init__("Sina")
        self.feed_url = "http://vip.stock.finance.sina.com.cn/quotes_service/view/vCI_NEWS.php"
    
    def search_stock_news(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """获取新浪财经滚动新闻"""
        # 检查缓存
        cache_file = self.cache_dir / f"{stock_code.replace('.', '_')}_news_{days}d.json"
        cached_news = self._load_cache(cache_file)
        if cached_news:
            print(f"[{self.name}] 使用缓存的 {len(cached_news)} 条新闻")
            return cached_news
        
        news_list = []
        
        try:
            # 获取股票代码（去掉后缀）
            symbol = stock_code.split('.')[0]
            
            # 新浪财经新闻 API
            url = f"http://api.finance.sina.com.cn/stocknews.php?symbol={symbol}"
            print(f"[{self.name}] 获取：{url}")
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=10)
            
            if response.status_code == 200:
                # 新浪财经返回的是 JavaScript 格式，需要解析
                content = response.text
                news_list = self._parse_sina_news(content, stock_name, stock_code)
            else:
                print(f"[{self.name}] API 返回错误：{response.status_code}")
            
        except requests.Timeout:
            print(f"[{self.name}] 请求超时")
        except Exception as e:
            print(f"[{self.name}] 获取失败：{e}")
        
        # 保存缓存
        if news_list:
            self._save_cache(cache_file, news_list)
        
        return news_list
    
    def _parse_sina_news(self, content: str, stock_name: str, stock_code: str) -> List[Dict]:
        """解析新浪财经新闻"""
        news_list = []
        
        # 新浪财经格式：var news_list = [{title: '...', url: '...', time: '...', source: '...'}, ...];
        import re
        
        # 提取新闻条目
        pattern = r"\{[^}]*title[^}]*\}"
        matches = re.findall(pattern, content)
        
        for match in matches:
            try:
                # 提取标题
                title_match = re.search(r"title:\s*'([^']*)'", match)
                # 提取 URL
                url_match = re.search(r"url:\s*'([^']*)'", match)
                # 提取时间
                time_match = re.search(r"time:\s*'([^']*)'", match)
                # 提取来源
                source_match = re.search(r"source:\s*'([^']*)'", match)
                
                if title_match and url_match:
                    title = title_match.group(1)
                    url = url_match.group(1)
                    time_str = time_match.group(1) if time_match else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    source = source_match.group(1) if source_match else "新浪财经"
                    
                    news_list.append({
                        "title": title,
                        "content": title,
                        "source": source,
                        "url": url,
                        "publish_time": time_str,
                        "sentiment": "neutral"
                    })
            except Exception as e:
                continue
        
        print(f"[{self.name}] 解析到 {len(news_list)} 条新闻")
        return news_list


class OpenClawNewsSource(NewsSource):
    """使用 DuckDuckGo 搜索股票新闻（OpenClaw 内置 web_search）"""
    
    def __init__(self):
        super().__init__("OpenClaw")
        self.search_url = "https://html.duckduckgo.com/html/"
    
    def search_stock_news(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """使用 DuckDuckGo 搜索股票新闻"""
        # 检查缓存
        cache_file = self.cache_dir / f"{stock_code.replace('.', '_')}_oc_news_{days}d.json"
        cached_news = self._load_cache(cache_file)
        if cached_news:
            print(f"[{self.name}] 使用缓存的 {len(cached_news)} 条新闻")
            return cached_news
        
        news_list = []
        
        try:
            # DuckDuckGo 搜索
            query = f"{stock_name} {stock_code} 新闻 股票"
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            }
            
            data = {
                'q': query,
                'kl': 'cn-zh'
            }
            
            print(f"[{self.name}] 搜索：{query}")
            
            response = requests.post(
                self.search_url,
                data=data,
                headers=headers,
                timeout=10
            )
            
            if response.status_code == 200:
                news_list = self._parse_ddg_news(response.text, stock_name, stock_code)
            else:
                print(f"[{self.name}] 搜索返回错误：{response.status_code}")
            
        except requests.Timeout:
            print(f"[{self.name}] 请求超时")
        except Exception as e:
            print(f"[{self.name}] 搜索失败：{e}")
        
        # 保存缓存
        if news_list:
            self._save_cache(cache_file, news_list)
        
        return news_list
    
    def _parse_ddg_news(self, html: str, stock_name: str, stock_code: str) -> List[Dict]:
        """解析 DuckDuckGo 搜索结果"""
        news_list = []
        import re
        
        try:
            # 提取标题和链接
            title_pattern = r'<a class="result__a"[^>]*>([^<]+)</a>'
            url_pattern = r'<a class="result__a" href="([^"]+)"'
            
            titles = re.findall(title_pattern, html)
            urls = re.findall(url_pattern, html)
            
            for i, title in enumerate(titles[:15]):
                url = urls[i] if i < len(urls) else ""
                # 清理标题
                title = re.sub(r'<[^>]+>', '', title).strip()
                
                if title and len(title) > 10:
                    news_list.append({
                        "title": title,
                        "content": title,
                        "source": "OpenClaw",
                        "url": url,
                        "publish_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "sentiment": "neutral"
                    })
        except Exception as e:
            print(f"[{self.name}] 解析失败：{e}")
        
        print(f"[{self.name}] 解析到 {len(news_list)} 条新闻")
        return news_list


class EastmoneyNewsSource(NewsSource):
    """使用东方财富网滚动新闻"""
    
    def __init__(self):
        super().__init__("Eastmoney")
        self.search_url = "https://search-api-web.eastmoney.com/web/search"
    
    def search_stock_news(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """获取东方财富新闻"""
        # 检查缓存
        cache_file = self.cache_dir / f"{stock_code.replace('.', '_')}_news_{days}d.json"
        cached_news = self._load_cache(cache_file)
        if cached_news:
            print(f"[{self.name}] 使用缓存的 {len(cached_news)} 条新闻")
            return cached_news
        
        news_list = []
        
        try:
            # 东方财富搜索 API
            params = {
                'keyword': stock_name,
                'stockcode': stock_code.split('.')[0],
                'market': 'cn' if '.SH' in stock_code or '.SZ' in stock_code else 'hk',
                'newsweb': 'news',
                'sort': 'pt',
                'style': '1',
                'pageindex': '1',
                'pagesize': '20'
            }
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
                'Referer': 'https://www.eastmoney.com/'
            }
            
            print(f"[{self.name}] 搜索：{stock_name}")
            
            response = requests.get(
                self.search_url,
                params=params,
                headers=headers,
                timeout=10
            )
            
            if response.status_code == 200:
                content = response.text
                news_list = self._parse_eastmoney(content, stock_name, stock_code)
            else:
                print(f"[{self.name}] API 返回错误：{response.status_code}")
            
        except requests.Timeout:
            print(f"[{self.name}] 请求超时")
        except Exception as e:
            print(f"[{self.name}] 获取失败：{e}")
        
        # 保存缓存
        if news_list:
            self._save_cache(cache_file, news_list)
        
        return news_list
    
    def _parse_eastmoney(self, content: str, stock_name: str, stock_code: str) -> List[Dict]:
        """解析东方财富搜索结果"""
        news_list = []
        import re
        
        # 东方财富返回 JSONP，提取 JSON 部分
        json_match = re.search(r'\((.*)\)', content)
        if not json_match:
            return []
        
        try:
            data = json.loads(json_match.group(1))
            records = data.get('Data', {}).get('News', [])
            
            for record in records:
                title = record.get('Title', '')
                url = record.get('Url', '')
                time_str = record.get('ShowTime', '')
                
                if title and stock_name in title:
                    news_list.append({
                        "title": title,
                        "content": title,
                        "source": "东方财富",
                        "url": url,
                        "publish_time": time_str,
                        "sentiment": "neutral"
                    })
        except Exception as e:
            print(f"[{self.name}] 解析失败：{e}")
        
        print(f"[{self.name}] 解析到 {len(news_list)} 条新闻")
        return news_list


class EastmoneyMiaoxiangNewsSource(NewsSource):
    """使用东方财富网资讯（东财妙想）"""
    
    def __init__(self):
        super().__init__("EastmoneyMiaoxiang")
        # 使用东方财富搜索 API（与 EastmoneyNewsSource 相同，但作为独立源）
        self.search_url = "https://search-api-web.eastmoney.com/web/search"
    
    def search_stock_news(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """获取东财妙想新闻"""
        # 检查缓存
        cache_file = self.cache_dir / f"{stock_code.replace('.', '_')}_mx_news_{days}d.json"
        cached_news = self._load_cache(cache_file)
        if cached_news:
            print(f"[{self.name}] 使用缓存的 {len(cached_news)} 条新闻")
            return cached_news
        
        news_list = []
        
        try:
            # 东方财富搜索 API
            params = {
                'keyword': stock_name,
                'stockcode': stock_code.split('.')[0],
                'market': 'cn' if '.SH' in stock_code or '.SZ' in stock_code else 'hk',
                'newsweb': 'news',
                'sort': 'pt',
                'style': '1',
                'pageindex': '1',
                'pagesize': '15'
            }
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
                'Referer': 'https://www.eastmoney.com/'
            }
            
            print(f"[{self.name}] 搜索：{stock_name}")
            
            response = requests.get(
                self.search_url,
                params=params,
                headers=headers,
                timeout=10
            )
            
            if response.status_code == 200:
                content = response.text
                news_list = self._parse_mx_news(content, stock_name, stock_code)
            else:
                print(f"[{self.name}] API 返回错误：{response.status_code}")
            
        except requests.Timeout:
            print(f"[{self.name}] 请求超时")
        except Exception as e:
            print(f"[{self.name}] 获取失败：{e}")
        
        # 保存缓存
        if news_list:
            self._save_cache(cache_file, news_list)
        
        return news_list
    
    def _parse_mx_news(self, content: str, stock_name: str, stock_code: str) -> List[Dict]:
        """解析东财妙想新闻"""
        news_list = []
        import re
        
        # 东方财富返回 JSONP，提取 JSON 部分
        json_match = re.search(r'\((.*)\)', content)
        if not json_match:
            return []
        
        try:
            data = json.loads(json_match.group(1))
            records = data.get('Data', {}).get('News', [])
            
            for record in records:
                title = record.get('Title', '')
                url = record.get('Url', '')
                time_str = record.get('ShowTime', '')
                
                if title:
                    news_list.append({
                        "title": title,
                        "content": title,
                        "source": "东财妙想",
                        "url": url,
                        "publish_time": time_str,
                        "sentiment": "neutral"
                    })
        except Exception as e:
            print(f"[{self.name}] 解析失败：{e}")
        
        print(f"[{self.name}] 解析到 {len(news_list)} 条新闻")
        return news_list


class CLSNewsSource(NewsSource):
    """使用财联社（快速财经新闻）"""
    
    def __init__(self):
        super().__init__("CLS")
        # 财联社电报 API
        self.api_url = "https://www.cls.cn/api/page/20"
    
    def search_stock_news(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """获取财联社新闻"""
        # 检查缓存
        cache_file = self.cache_dir / f"{stock_code.replace('.', '_')}_cls_news_{days}d.json"
        cached_news = self._load_cache(cache_file)
        if cached_news:
            print(f"[{self.name}] 使用缓存的 {len(cached_news)} 条新闻")
            return cached_news
        
        news_list = []
        
        try:
            # 财联社 API - 获取最新电报
            params = {
                'category_id': '1',
                'last_time': '',
            }
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
                'Referer': 'https://www.cls.cn/'
            }
            
            print(f"[{self.name}] 获取最新电报...")
            
            response = requests.get(
                self.api_url,
                params=params,
                headers=headers,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                # 调试输出
                print(f"[{self.name}] API 返回数据结构：{list(data.keys()) if isinstance(data, dict) else type(data)}")
                news_list = self._parse_cls_news(data, stock_name, stock_code)
            else:
                print(f"[{self.name}] API 返回错误：{response.status_code}")
            
        except requests.Timeout:
            print(f"[{self.name}] 请求超时")
        except Exception as e:
            print(f"[{self.name}] 获取失败：{e}")
        
        # 保存缓存
        if news_list:
            self._save_cache(cache_file, news_list)
        
        return news_list
    
    def _parse_cls_news(self, data: Dict, stock_name: str, stock_code: str) -> List[Dict]:
        """解析财联社新闻"""
        news_list = []
        
        try:
            # 财联社返回的数据结构可能有多种格式
            records = []
            if isinstance(data, dict):
                records = data.get('data', {}).get('article_list', []) or \
                          data.get('data', {}).get('roll_data', []) or \
                          data.get('data', [])
            elif isinstance(data, list):
                records = data
            
            for record in records:
                if isinstance(record, dict):
                    title = record.get('title', '') or record.get('content', '') or record.get('brief', '')
                    url = record.get('share_url', '') or record.get('url', '') or record.get('link', '')
                    time_str = record.get('ctime', '') or record.get('publish_time', '') or record.get('time', '')
                    
                    if title:
                        # 转换时间戳
                        if time_str and str(time_str).isdigit():
                            time_str = datetime.fromtimestamp(int(time_str)).strftime("%Y-%m-%d %H:%M:%S")
                        
                        news_list.append({
                            "title": title,
                            "content": title,
                            "source": "财联社",
                            "url": url,
                            "publish_time": time_str,
                            "sentiment": "neutral"
                        })
        except Exception as e:
            print(f"[{self.name}] 解析失败：{e}")
            import traceback
            traceback.print_exc()
        
        print(f"[{self.name}] 解析到 {len(news_list)} 条新闻")
        return news_list


class WebSearchNewsSource(NewsSource):
    """使用 DuckDuckGo API 搜索新闻"""
    
    def __init__(self):
        super().__init__("DuckDuckGo")
        self.search_url = "https://api.duckduckgo.com/"
    
    def search_stock_news(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """使用 DuckDuckGo 搜索股票新闻"""
        # 检查缓存
        cache_file = self.cache_dir / f"{stock_code.replace('.', '_')}_news_{days}d.json"
        cached_news = self._load_cache(cache_file)
        if cached_news:
            print(f"[{self.name}] 使用缓存的 {len(cached_news)} 条新闻")
            return cached_news
        
        news_list = []
        
        try:
            query = f"{stock_name} {stock_code} 股票 新闻"
            print(f"[{self.name}] 搜索：{query}")
            
            params = {
                'q': query,
                'format': 'json',
                'no_html': '1',
                'skip_disambig': '1',
            }
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
            }
            
            response = requests.get(
                self.search_url,
                params=params,
                headers=headers,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                news_list = self._parse_ddg_results(data, stock_name, stock_code)
            
        except requests.Timeout:
            print(f"[{self.name}] 搜索超时")
        except Exception as e:
            print(f"[{self.name}] 搜索失败：{e}")
        
        if news_list:
            self._save_cache(cache_file, news_list)
        
        return news_list
    
    def _parse_ddg_results(self, data: Dict, stock_name: str, stock_code: str) -> List[Dict]:
        """解析 DuckDuckGo 搜索结果"""
        news_list = []
        
        if data.get('AbstractText'):
            news_list.append({
                "title": data.get('Heading', ''),
                "content": data.get('AbstractText', ''),
                "source": "DuckDuckGo",
                "url": data.get('AbstractURL', ''),
                "publish_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "sentiment": "neutral"
            })
        
        for topic in data.get('RelatedTopics', []):
            if 'Text' in topic and 'FirstURL' in topic:
                title = topic['Text']
                url = topic['FirstURL']
                if stock_name in title or len(title) > 20:
                    news_list.append({
                        "title": title,
                        "content": title,
                        "source": "DuckDuckGo",
                        "url": url,
                        "publish_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "sentiment": "neutral"
                    })
        
        return news_list


class NewsAggregator:
    """新闻聚合器 - 仅使用真实新闻源"""
    
    def __init__(self):
        self.sources = [
            EastmoneyNewsSource(),
            EastmoneyMiaoxiangNewsSource(),
            CLSNewsSource(),
            OpenClawNewsSource(),
            SinaNewsSource(),
            WebSearchNewsSource(),
        ]
    
    def search_stock_news(self, stock_code: str, stock_name: str, days: int = 7) -> List[Dict]:
        """从所有新闻源搜索股票新闻"""
        all_news = []
        
        # 尝试所有真实新闻源
        for source in self.sources:
            print(f"[NewsAggregator] 从 {source.name} 获取新闻...")
            news = source.search_stock_news(stock_code, stock_name, days)
            if news:
                print(f"[NewsAggregator] {source.name} 获取到 {len(news)} 条新闻")
                all_news.extend(news)
        
        # 去重
        seen_titles = set()
        unique_news = []
        for news in all_news:
            title = news.get("title", "")
            if title not in seen_titles:
                seen_titles.add(title)
                unique_news.append(news)
        
        print(f"[NewsAggregator] 去重后共 {len(unique_news)} 条新闻")
        return unique_news


class NewsSentimentAnalyzer:
    """新闻情绪分析器 - 优化版"""
    
    def __init__(self):
        # 强利好关键词（权重 2）
        self.strong_bullish = [
            "涨停", "重组", "收购", "并购", "重大合同", "中标", "定增",
            "业绩暴增", "扭亏为盈", "历史新高", "突破新高", "供不应求",
            "垄断", "独家", "首发", "填补空白", "国产替代", "卡脖子",
            "政策扶持", "财政补贴", "税收优惠", "降息", "降准", "宽松"
        ]
        
        # 普通利好关键词（权重 1）
        self.weak_bullish = [
            "上涨", "利好", "增长", "突破", "盈利", "收益", "订单", "签约",
            "合作", "创新", "技术突破", "产能", "扩张", "市场份额",
            "龙头", "领先", "优势", "复苏", "回暖", "预增", "向好",
            "放量", "拉升", "主力", "增持", "回购", "分红", "高送转"
        ]
        
        # 强利空关键词（权重 2）
        self.strong_bearish = [
            "跌停", "退市", "ST", "*ST", "暴雷", "崩盘", "暴跌", "闪崩",
            "亏损", "巨亏", "债务违约", "破产", "倒闭", "立案调查",
            "处罚", "罚款", "谴责", "警示函", "监管函", "减持", "清仓式减持",
            "质押爆仓", "资金链断裂", "财务造假", "欺诈发行"
        ]
        
        # 普通利空关键词（权重 1）
        self.weak_bearish = [
            "下跌", "利空", "下滑", "抛售", "诉讼", "风险", "警告",
            "延期", "取消", "终止", "违约", "债务", "危机", "不及预期",
            "收缩", "裁员", "放缓", "下滑", "萎缩", "低迷", "疲软",
            "解禁", "套现", "阴跌", "回调", "破发"
        ]
        
        # 一级重要关键词（国家级政策/重大事件）
        self.level1_keywords = [
            "国家级", "国务院", "央行", "发改委", "证监会", "政治局",
            "政策落地", "重磅", "重大", "战略", "规划", "十四五",
            "碳达峰", "碳中和", "一带一路", "自贸区", "特区"
        ]
        
        # 二级重要关键词（行业级/公司级）
        self.level2_keywords = [
            "行业", "产业链", "板块", "涨价", "技术突破", "创新",
            "合作", "签约", "订单", "新品", "专利", "认证", "突破"
        ]
        
        # 噪音词（出现时降低置信度）
        self.noise_keywords = [
            "传闻", "疑似", "或", "可能", "据悉", "传", "疑", "曝",
            "网友", "爆料", "猜测", "分析", "预计", "或达", "有望"
        ]
    
    def analyze_news_sentiment(self, news_list: List[Dict]) -> Dict:
        """分析新闻情绪 - 优化版（加权评分 + 噪音过滤）"""
        if not news_list:
            return {
                "market_sentiment": "neutral",
                "sentiment_score": 0.0,
                "confidence": 0.0,
                "bullish_count": 0,
                "bearish_count": 0,
                "neutral_count": 0,
                "strong_bullish": 0,
                "strong_bearish": 0,
                "has_noise": 0
            }
        
        bullish_score = 0.0
        bearish_score = 0.0
        bullish_count = 0
        bearish_count = 0
        neutral_count = 0
        strong_bullish = 0
        strong_bearish = 0
        has_noise = 0
        
        for news in news_list:
            title = news.get("title", "") + " " + news.get("content", "")
            
            # 检测噪音词
            has_noise_flag = any(kw in title for kw in self.noise_keywords)
            if has_noise_flag:
                has_noise += 1
            
            # 计算利好分数（加权）
            bull_score = 0
            if any(kw in title for kw in self.strong_bullish):
                bull_score += 2
                strong_bullish += 1
            if any(kw in title for kw in self.weak_bullish):
                bull_score += 1
                if bull_score == 1:
                    bullish_count += 1
            
            # 计算利空分数（加权）
            bear_score = 0
            if any(kw in title for kw in self.strong_bearish):
                bear_score += 2
                strong_bearish += 1
            if any(kw in title for kw in self.weak_bearish):
                bear_score += 1
                if bear_score == 1:
                    bearish_count += 1
            
            # 应用噪音惩罚（降低 50% 权重）
            if has_noise_flag:
                bull_score *= 0.5
                bear_score *= 0.5
            
            bullish_score += bull_score
            bearish_score += bear_score
            
            # 重要性加分
            if bull_score > 0 or bear_score > 0:
                if bull_score > bear_score:
                    if any(kw in title for kw in self.level1_keywords):
                        bullish_score += 1
                    elif any(kw in title for kw in self.level2_keywords):
                        bullish_score += 0.5
                else:
                    if any(kw in title for kw in self.level1_keywords):
                        bearish_score += 1
                    elif any(kw in title for kw in self.level2_keywords):
                        bearish_score += 0.5
            else:
                neutral_count += 1
        
        # 计算最终情绪得分
        total_score = bullish_score + bearish_score
        if total_score > 0:
            sentiment_score = (bullish_score - bearish_score) / total_score
        else:
            sentiment_score = 0.0
        
        # 计算置信度
        valid_count = bullish_count + bearish_count + neutral_count
        confidence = valid_count / len(news_list) if news_list else 0.0
        
        # 判断市场情绪
        if sentiment_score > 0.3:
            market_sentiment = "bullish"
        elif sentiment_score < -0.3:
            market_sentiment = "bearish"
        else:
            market_sentiment = "neutral"
        
        return {
            "market_sentiment": market_sentiment,
            "sentiment_score": round(sentiment_score, 3),
            "confidence": round(confidence, 3),
            "bullish_count": bullish_count,
            "bearish_count": bearish_count,
            "neutral_count": neutral_count,
            "strong_bullish": strong_bullish,
            "strong_bearish": strong_bearish,
            "has_noise": has_noise
        }


if __name__ == "__main__":
    # 测试
    aggregator = NewsAggregator()
    analyzer = NewsSentimentAnalyzer()
    
    # 测试贵州茅台
    news = aggregator.search_stock_news("600519.SH", "贵州茅台", days=7)
    print(f"\n获取到 {len(news)} 条新闻\n")
    
    if news:
        for n in news[:5]:
            print(f"- {n['title']} [{n['source']}]")
        
        sentiment = analyzer.analyze_news_sentiment(news)
        print(f"\n情绪分析：{sentiment['market_sentiment']} (得分：{sentiment['sentiment_score']})")
        print(f"利好：{sentiment['bullish_count']} | 利空：{sentiment['bearish_count']} | 中性：{sentiment['neutral_count']}")
    else:
        print("未获取到新闻")
