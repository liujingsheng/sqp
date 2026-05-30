#!/usr/bin/env python3
"""
新闻聚合器 - 多源财经新闻抓取
接入: 东方财富公告、CCTV新闻、财新快讯、新浪财经、Tavily搜索
"""
import sys, os, json, time, re, requests
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

import akshare as ak
import pandas as pd


class NewsAggregator:
    """多源新闻聚合器"""
    
    def __init__(self, cache_dir: str = None):
        if cache_dir is None:
            cache_dir = str(Path(__file__).parent / 'data' / 'news_cache')
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        }
    
    def fetch_all(self, keyword: str, stock_code: str = None) -> Dict:
        """
        抓取所有源的新闻
        
        Returns:
            {
                'announcements': [...],   # 公司公告
                'stock_news': [...],      # 个股新闻
                'industry_news': [...],   # 行业新闻
                'macro_news': [...],      # 宏观新闻
                'global_news': [...],     # 国际行情
                'summary': str            # 汇总摘要
            }
        """
        result = {
            'keyword': keyword,
            'stock_code': stock_code,
            'fetch_time': datetime.now().isoformat(),
            'announcements': [],
            'stock_news': [],
            'industry_news': [],
            'macro_news': [],
            'global_news': [],
        }
        
        # 1. 东方财富公告 (最稳定，官方数据)
        if stock_code:
            self._fetch_eastmoney_announcements(result, stock_code)
        
        # 2. 新浪财经滚动新闻
        self._fetch_sina_news(result, keyword)
        
        # 3. CCTV新闻 (宏观)
        self._fetch_cctv_news(result)
        
        # 4. 财新快讯 (行业)
        self._fetch_caixin_news(result, keyword)
        
        # 5. Tavily搜索 (国际视角)
        self._fetch_tavily_news(result, keyword)
        
        # 6. 东方财富行业新闻
        if stock_code:
            self._fetch_eastmoney_stock_news(result, stock_code)
        
        # 去重
        self._deduplicate(result)
        
        return result
    
    def _fetch_eastmoney_announcements(self, result: Dict, code: str):
        """东方财富公告"""
        try:
            url = 'https://np-anotice-stock.eastmoney.com/api/security/ann'
            params = {
                'sr': -1, 'page_size': 15, 'page_index': 1,
                'ann_type': 'A', 'client_source': 'web',
                'stock_list': code
            }
            resp = requests.get(url, params=params, headers=self.headers, timeout=15)
            data = resp.json()
            for item in data.get('data', {}).get('list', [])[:10]:
                result['announcements'].append({
                    'source': '东方财富公告',
                    'title': item.get('title', ''),
                    'date': item.get('notice_date', '')[:10],
                    'url': f"https://data.eastmoney.com/notices/detail/{code}/{item.get('art_code','')}.html",
                    'type': 'announcement'
                })
        except Exception as e:
            pass
    
    def _fetch_eastmoney_stock_news(self, result: Dict, code: str):
        """东方财富个股新闻 (F10接口)"""
        try:
            # 用东方财富个股新闻页面
            url = f'https://emweb.securities.eastmoney.com/pc_news/index'
            # 备用: 直接搜索API
            url2 = 'https://searchapi.eastmoney.com/bussiness/Web/GetCMSSearchResult'
            params = {
                'type': '8196', 'pageindex': 1, 'pagesize': 10,
                'keyword': code, 'name': 'zixun'
            }
            resp = requests.get(url2, params=params, headers=self.headers, timeout=15)
            if resp.status_code == 200 and len(resp.text) > 100:
                try:
                    data = resp.json()
                    if isinstance(data, dict):
                        for item in data.get('Data', [])[:8]:
                            result['stock_news'].append({
                                'source': '东财资讯',
                                'title': item.get('Title', '') or item.get('title', ''),
                                'date': item.get('Date', '') or item.get('ShowDate', ''),
                                'url': item.get('Url', ''),
                            })
                except:
                    pass
        except Exception:
            pass
    
    def _fetch_sina_news(self, result: Dict, keyword: str):
        """新浪财经滚动新闻"""
        try:
            df = ak.stock_info_global_sina()
            if df is not None and not df.empty:
                mask = df['内容'].str.contains(keyword, case=False, na=False)
                matched = df[mask]
                for _, row in matched.head(10).iterrows():
                    result['stock_news'].append({
                        'source': '新浪财经',
                        'title': str(row['内容'])[:120],
                        'date': str(row['时间']),
                    })
                # 不匹配的也加入宏观
                for _, row in df.head(10).iterrows():
                    result['macro_news'].append({
                        'source': '新浪财经',
                        'title': str(row['内容'])[:120],
                        'date': str(row['时间']),
                    })
        except Exception:
            pass
    
    def _fetch_cctv_news(self, result: Dict):
        """CCTV新闻 (宏观政策)"""
        try:
            today = datetime.now().strftime('%Y%m%d')
            df = ak.news_cctv(date=today)
            if df is not None and not df.empty:
                for _, row in df.head(10).iterrows():
                    result['macro_news'].append({
                        'source': 'CCTV',
                        'title': str(row['title'])[:100],
                        'date': str(row.get('date', today)),
                        'content': str(row.get('content', ''))[:200],
                    })
        except Exception:
            pass
    
    def _fetch_caixin_news(self, result: Dict, keyword: str):
        """财新快讯"""
        try:
            df = ak.stock_news_main_cx()
            if df is not None and not df.empty:
                for _, row in df.head(20).iterrows():
                    title = str(row['summary'])[:120]
                    item = {
                        'source': '财新',
                        'title': title,
                        'url': str(row.get('url', '')),
                    }
                    if keyword and keyword in title:
                        result['stock_news'].append(item)
                    elif any(w in title for w in ['市场', 'A股', '沪指', '深指', '央行', '证监会', 'GDP', '利率']):
                        result['macro_news'].append(item)
                    elif any(w in title for w in ['科技', '芯片', '存储', '半导体', 'AI', '人工智能']):
                        result['industry_news'].append(item)
        except Exception:
            pass
    
    def _fetch_tavily_news(self, result: Dict, keyword: str):
        """Tavily国际搜索"""
        try:
            api_url, api_key = self._get_tavily_config()
            if not api_key:
                return
            
            import urllib.request
            data = json.dumps({
                'query': f'{keyword} stock news today',
                'search_depth': 'advanced',
                'topic': 'news',
                'max_results': 5,
                'include_answer': True,
            }).encode()
            req = urllib.request.Request(api_url, data=data,
                headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'})
            resp = urllib.request.urlopen(req, timeout=15)
            resp_data = json.loads(resp.read())
            
            for item in resp_data.get('results', [])[:5]:
                result['global_news'].append({
                    'source': 'Tavily',
                    'title': item.get('title', '')[:120],
                    'url': item.get('url', ''),
                    'score': item.get('score', 0),
                })
            
            answer = resp_data.get('answer', '')
            if answer:
                result['global_news'].append({
                    'source': 'Tavily AI',
                    'title': answer[:200],
                })
        except Exception:
            pass
    
    def _get_tavily_config(self):
        """获取Tavily API配置"""
        import yaml
        try:
            config_path = Path.home() / '.openclaw' / 'config.yaml'
            with open(config_path) as f:
                config = yaml.safe_load(f)
            tavily = config.get('skills', {}).get('entries', {}).get('tavily', {})
            if tavily.get('enabled') and tavily.get('apiKey'):
                return 'https://api.tavily.com/search', tavily['apiKey']
        except:
            pass
        return None, None
    
    def _deduplicate(self, result: Dict):
        """按标题去重"""
        for key in ['announcements', 'stock_news', 'industry_news', 'macro_news', 'global_news']:
            seen = set()
            unique = []
            for item in result[key]:
                title = item.get('title', '')[:60]
                if title and title not in seen:
                    seen.add(title)
                    unique.append(item)
            result[key] = unique
    
    def to_prompt_text(self, result: Dict, max_items: int = 30) -> str:
        """转换为LLM可用的文本格式"""
        lines = [f"📰 新闻聚合: {result['keyword']} | {result.get('fetch_time','')[:16]}"]
        
        sections = [
            ('📋 公司公告', 'announcements'),
            ('📈 个股新闻', 'stock_news'),
            ('🏭 行业动态', 'industry_news'),
            ('🏛 宏观政策', 'macro_news'),
            ('🌍 国际行情', 'global_news'),
        ]
        
        total = 0
        for section_name, key in sections:
            items = result.get(key, [])
            if not items:
                continue
            lines.append(f'\n{section_name} ({len(items)}条):')
            for item in items[:8]:
                if total >= max_items:
                    break
                title = item.get('title', '')
                date = item.get('date', '')
                source = item.get('source', '')
                prefix = f"  [{date}] " if date else "  "
                lines.append(f"{prefix}[{source}] {title[:100]}")
                total += 1
        
        return '\n'.join(lines)


# ============================================================
# CLI
# ============================================================

if __name__ == '__main__':
    keyword = sys.argv[1] if len(sys.argv) > 1 else '江波龙'
    code = sys.argv[2] if len(sys.argv) > 2 else '301308'
    
    print(f'🔍 搜索: {keyword} ({code})')
    agg = NewsAggregator()
    result = agg.fetch_all(keyword, code)
    
    print(agg.to_prompt_text(result))
    
    # 保存
    cache_file = agg.cache_dir / f'{code}_{datetime.now().strftime("%Y%m%d_%H%M")}.json'
    with open(cache_file, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    print(f'\n📁 已缓存: {cache_file}')

