#!/usr/bin/env python3
"""
refresh_news_sentiment.py — 批量刷新新闻源
为 stock_pool.json 中所有股票获取最近30天的新闻，保存到 data/news_snapshots/

用法:
    python3 tools/refresh_news_sentiment.py              # 全量刷新
    python3 tools/refresh_news_sentiment.py --resume      # 跳过已有快照
    python3 tools/refresh_news_sentiment.py --symbol 600519  # 单只股票
    python3 tools/refresh_news_sentiment.py --max 10      # 限前N只（测试用）
"""
import json, os, sys, time, hashlib, re
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from urllib.parse import quote_plus

import requests

# ── 项目路径 ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

# ── 常量 ──────────────────────────────────────────────────
STOCK_POOL_PATH = PROJECT_ROOT / 'stock_pool.json'
SNAPSHOT_DIR = PROJECT_ROOT / 'data' / 'news_snapshots'
CACHE_DIR = PROJECT_ROOT / 'data' / 'news_cache'  # 兼容已有缓存
NEWS_DAYS = 30        # 抓取最近多少天的新闻
REQUEST_DELAY = 0.5   # API请求间隔（秒）
REQUEST_TIMEOUT = 15

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': '*/*',
    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
}


# ═══════════════════════════════════════════════════════════
#  股票代码工具
# ═══════════════════════════════════════════════════════════

def normalize_symbol(code: str) -> str:
    """纯数字代码 → 带后缀的完整代码"""
    code = code.strip().upper()
    # 已带后缀
    if '.' in code:
        return code
    # SZ/SH 前缀
    if code.startswith('SZ') or code.startswith('SH'):
        return f"{code[2:]}.{code[:2]}"
    if code.startswith('BJ') or code.startswith('BK'):
        return f"{code[2:]}.{code[:2]}"
    # 纯数字
    if code.startswith(('60', '688')):
        return f"{code}.SH"
    elif code.startswith(('00', '30', '01')):  # 01开头如01088是港股，但a股也走深市
        return f"{code}.SZ"
    elif code.startswith(('4', '8')):
        return f"{code}.BJ"
    return f"{code}.SZ"


def get_cache_filename(code: str) -> str:
    """生成缓存文件名 (如 000333_SZ.json)"""
    sym = normalize_symbol(code)
    return sym.replace('.', '_') + '.json'


def extract_code(symbol: str) -> str:
    """从完整代码中提取纯数字"""
    return symbol.replace('.SH', '').replace('.SZ', '').replace('.HK', '').replace('.BJ', '')


def get_stock_name(symbol: str, pool: List[Dict]) -> str:
    """从股票池获取股票名称"""
    for s in pool:
        if s['symbol'] == symbol or normalize_symbol(s['symbol']) == normalize_symbol(symbol):
            return s.get('name', '')
    return ''


# ═══════════════════════════════════════════════════════════
#  新闻抓取器
# ═══════════════════════════════════════════════════════════

class NewsFetcher:
    """多源新闻抓取器（专为批量刷新优化）"""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.cutoff_date = datetime.now() - timedelta(days=NEWS_DAYS)

    def is_recent(self, date_str: str) -> bool:
        """判断日期是否在30天内"""
        if not date_str:
            return True
        try:
            # 尝试多种日期格式
            for fmt in ['%Y-%m-%d', '%Y-%m-%d %H:%M:%S', '%Y%m%d', '%Y-%m-%dT%H:%M:%S']:
                try:
                    dt = datetime.strptime(date_str[:19].strip(), fmt)
                    return dt >= self.cutoff_date
                except ValueError:
                    continue
        except:
            pass
        return True  # 无法解析则保留

    def fetch_eastmoney_stock_news(self, code: str) -> List[Dict]:
        """东方财富个股新闻 (同 akshare stock_news_em, 修复了\u3000bug)"""
        items = []
        url = "https://search-api-web.eastmoney.com/search/jsonp"
        inner_param = {
            "uid": "",
            "keyword": code,
            "type": ["cmsArticleWebOld"],
            "client": "web",
            "clientType": "web",
            "clientVersion": "curr",
            "param": {
                "cmsArticleWebOld": {
                    "searchScope": "default",
                    "sort": "default",
                    "pageIndex": 1,
                    "pageSize": 30,
                    "preTag": "<em>",
                    "postTag": "</em>",
                }
            },
        }
        params = {
            "cb": "callback",
            "param": json.dumps(inner_param, ensure_ascii=False),
            "_": str(int(time.time() * 1000)),
        }
        try:
            r = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            data_text = r.text
            # 解析 JSONP
            data_json = json.loads(data_text.strip("callback(")[:-1])
            articles = data_json.get("result", {}).get("cmsArticleWebOld", [])
            for art in articles:
                title = self._clean_html(art.get("title", ""))
                content = self._clean_html(art.get("content", ""))
                date_str = art.get("date", "")
                if not self.is_recent(date_str):
                    continue
                items.append({
                    "title": title,
                    "content": content[:500],
                    "date": date_str[:10] if date_str else "",
                    "source": art.get("mediaName", "东方财富"),
                    "url": f"http://finance.eastmoney.com/a/{art.get('code', '')}.html" if art.get('code') else "",
                })
        except Exception as e:
            print(f"    [WARN] 东方财富新闻抓取失败: {e}")
        return items

    def fetch_eastmoney_announcements(self, code: str) -> List[Dict]:
        """东方财富公告"""
        items = []
        # 公告API需要6位数字不带后缀
        pure_code = extract_code(code)
        try:
            url = 'https://np-anotice-stock.eastmoney.com/api/security/ann'
            params = {
                'sr': -1, 'page_size': 15, 'page_index': 1,
                'ann_type': 'A', 'client_source': 'web',
                'stock_list': pure_code
            }
            r = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            data = r.json()
            for item in data.get('data', {}).get('list', [])[:10]:
                date_str = item.get('notice_date', '')[:10]
                if not self.is_recent(date_str):
                    continue
                items.append({
                    'title': item.get('title', ''),
                    'content': '',
                    'date': date_str,
                    'source': '公司公告',
                    'url': f"https://data.eastmoney.com/notices/detail/{pure_code}/{item.get('art_code', '')}.html",
                })
        except Exception as e:
            print(f"    [WARN] 公告抓取失败: {e}")
        return items

    def fetch_from_sina(self, code: str, stock_name: str) -> List[Dict]:
        """新浪财经新闻（备用源）"""
        items = []
        pure_code = extract_code(code)
        try:
            # 使用新浪个股新闻API
            url = f"https://feed.mix.sina.com.cn/api/roll/get"
            params = {
                'pageid': '153',
                'lid': pure_code,
                'k': stock_name or pure_code,
                'num': 15,
                'page': 1,
            }
            r = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            data = r.json()
            for item in data.get('result', {}).get('data', []):
                date_str = item.get('ctime', '')
                if not self.is_recent(date_str):
                    continue
                items.append({
                    'title': item.get('title', ''),
                    'content': item.get('summary', ''),
                    'date': date_str[:10],
                    'source': '新浪财经',
                    'url': item.get('url', ''),
                })
        except Exception as e:
            print(f"    [WARN] 新浪新闻抓取失败: {e}")
        return items

    def fetch_all(self, code: str, stock_name: str = '') -> List[Dict]:
        """抓取所有源的新闻并合并去重"""
        all_news = []
        all_news.extend(self.fetch_eastmoney_stock_news(code))
        all_news.extend(self.fetch_eastmoney_announcements(code))
        if stock_name:
            all_news.extend(self.fetch_from_sina(code, stock_name))
        # 去重
        seen_titles = set()
        deduped = []
        for news in all_news:
            # 简化标题用于去重
            key = re.sub(r'[^\u4e00-\u9fff\w]', '', news['title'])[:40]
            if key and key not in seen_titles:
                seen_titles.add(key)
                deduped.append(news)
        return deduped

    @staticmethod
    def _clean_html(text: str) -> str:
        """清理HTML标签和\u3000字符"""
        if not text:
            return ''
        text = re.sub(r'<[^>]+>', '', text)
        text = text.replace('\u3000', ' ').replace('\r\n', ' ').replace('\n', ' ')
        return text.strip()


# ═══════════════════════════════════════════════════════════
#  主逻辑
# ═══════════════════════════════════════════════════════════

def load_stock_pool() -> List[Dict]:
    """加载股票池"""
    with open(STOCK_POOL_PATH, encoding='utf-8') as f:
        data = json.load(f)
    return data.get('watchlist', [])


def get_snapshot_path(code: str) -> Path:
    """获取新闻快照路径"""
    sym = normalize_symbol(code)
    fname = get_cache_filename(code)
    return SNAPSHOT_DIR / fname


def save_snapshot(code: str, news_list: List[Dict], stock_name: str = ''):
    """保存新闻快照"""
    path = get_snapshot_path(code)
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {
        'symbol': normalize_symbol(code),
        'code': extract_code(code),
        'name': stock_name,
        'fetch_time': datetime.now().isoformat(),
        'news_count': len(news_list),
        'news': news_list,
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False, default=str)
    print(f"    ✓ 已保存 {len(news_list)} 条新闻 → {path.name}")


def process_stock(stock: Dict, resume: bool = False) -> Dict:
    """处理单只股票"""
    code = stock['symbol']
    name = stock.get('name', '')
    sym = normalize_symbol(code)
    cache_fname = get_cache_filename(code)
    snapshot_path = get_snapshot_path(code)

    print(f"\n  [{code}] {name} ({sym})")

    # 检查已有快照
    if resume and snapshot_path.exists():
        try:
            with open(snapshot_path) as f:
                existing = json.load(f)
            if existing.get('news_count', 0) > 0:
                print(f"    ⏭ 已有快照 ({existing.get('news_count', 0)} 条新闻)，跳过")
                return {'symbol': code, 'name': name, 'status': 'skipped', 'news_count': existing.get('news_count', 0)}
        except:
            pass

    # 抓取新闻
    fetcher = NewsFetcher()
    news = fetcher.fetch_all(code, stock_name=name)
    save_snapshot(code, news, stock_name=name)

    return {'symbol': code, 'name': name, 'status': 'done', 'news_count': len(news)}


def main():
    import argparse
    parser = argparse.ArgumentParser(description='批量刷新新闻源')
    parser.add_argument('--resume', action='store_true', help='跳过已有快照')
    parser.add_argument('--symbol', type=str, default='', help='只处理单只股票')
    parser.add_argument('--max', type=int, default=0, help='最多处理N只股票（测试用）')
    args = parser.parse_args()

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

    # 加载股票池
    pool = load_stock_pool()
    print(f"📊 股票池共 {len(pool)} 只股票")
    if args.symbol:
        pool = [s for s in pool if s['symbol'] == args.symbol or extract_code(args.symbol) in s['symbol']]
        if not pool:
            print(f"❌ 未找到股票 {args.symbol}")
            return
        print(f"🎯 单只模式: {pool[0]['symbol']} {pool[0].get('name', '')}")
    if args.max and args.max < len(pool):
        pool = pool[:args.max]
        print(f"🔢 限制模式: 前 {args.max} 只")

    results = {'success': 0, 'skipped': 0, 'failed': 0, 'total_news': 0, 'details': []}

    for i, stock in enumerate(pool, 1):
        print(f"\n[{i}/{len(pool)}]", end='')
        try:
            result = process_stock(stock, resume=args.resume)
            results['details'].append(result)
            if result['status'] == 'done':
                results['success'] += 1
                results['total_news'] += result['news_count']
            else:
                results['skipped'] += 1
                results['total_news'] += result['news_count']
        except Exception as e:
            print(f"    ❌ 失败: {e}")
            import traceback; traceback.print_exc()
            results['failed'] += 1
            results['details'].append({'symbol': stock['symbol'], 'name': stock.get('name',''), 'status': 'failed', 'error': str(e)})

        # 速率控制
        if i < len(pool):
            time.sleep(REQUEST_DELAY)

    # 保存汇总
    results['total_stocks'] = len(pool)
    results['run_time'] = datetime.now().isoformat()
    summary_path = SNAPSHOT_DIR / 'refresh_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n{'='*50}")
    print(f"✅ 刷新完成!")
    print(f"   成功: {results['success']} | 跳过: {results['skipped']} | 失败: {results['failed']}")
    print(f"   总新闻数: {results['total_news']}")
    print(f"   汇总: {summary_path}")


if __name__ == '__main__':
    main()
