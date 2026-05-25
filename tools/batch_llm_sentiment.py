#!/usr/bin/env python3
"""
batch_llm_sentiment.py — 批量 LLM 情绪分析
对 data/news_snapshots/ 中所有股票的新闻，调用 DeepSeek Flash API 进行情绪分析，
结果保存到 data/llm_sentiment/{symbol}.json

用法:
    python3 tools/batch_llm_sentiment.py              # 全量分析
    python3 tools/batch_llm_sentiment.py --resume      # 跳过已有缓存的新闻
    python3 tools/batch_llm_sentiment.py --symbol 600519  # 单只股票
    python3 tools/batch_llm_sentiment.py --max 5       # 限前N只（测试用）
    python3 tools/batch_llm_sentiment.py --force       # 强制重新分析已有缓存
"""
import json, os, sys, time, hashlib, re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import requests

# ── 项目路径 ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

# ── 常量 ──────────────────────────────────────────────────
STOCK_POOL_PATH = PROJECT_ROOT / 'stock_pool.json'
SNAPSHOT_DIR = PROJECT_ROOT / 'data' / 'news_snapshots'   # 新闻快照目录
LLM_CACHE_DIR = PROJECT_ROOT / 'data' / 'llm_sentiment'   # LLM情绪缓存目录

# DeepSeek 配置
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_API_KEY = "sk-7fa49837fdb14a12abd6b30e4e4f6885"
DEEPSEEK_MODEL = "deepseek-v4-flash"

# 速率控制
REQ_PER_SECOND = 2        # DeepSeek Flash 通常支持较高并发
BATCH_INTERVAL = 0.3      # 请求间隔（秒）


# ═══════════════════════════════════════════════════════════
#  情绪分析 Prompt
# ═══════════════════════════════════════════════════════════

SENTIMENT_SYSTEM_PROMPT = """你是一位专业的中国A股财经新闻情绪分析师。你的任务是对每条新闻进行客观的情绪打分。

评分规则：
- 评分范围：-1.0（极度负面）到 +1.0（极度正面）
- 0.0 表示中性（无显著利好或利空）
- 0.1~0.3 轻微正面，0.4~0.6 中等正面，0.7~1.0 强烈正面
- -0.1~-0.3 轻微负面，-0.4~-0.6 中等负面，-0.7~-1.0 强烈负面

标签分类：
- positive: score > 0.1
- neutral: -0.1 <= score <= 0.1
- negative: score < -0.1

注意事项：
1. 关注新闻对该公司股价的实际影响，而非新闻本身的情感色彩
2. 公司日常经营公告（如常规人事变动、正常合同签订等）评为中性
3. 行业政策利好/利空需要客观评估影响程度
4. 个股重大利好（业绩大增、重大合同、政策利好等）可给高分
5. 个股重大利空（亏损、处罚、立案、退市风险等）可给低分
6. 如果新闻与该公司完全无关（其他行业、宏观数据等），适当降低影响力评分

请以JSON格式输出：{"score": 浮点数, "label": "positive/neutral/negative", "reasoning": "20字以内简要理由"}
"""


def build_analysis_prompt(title: str, content: str = '', stock_name: str = '') -> str:
    """构建单条新闻分析 prompt"""
    prompt = f"请分析以下新闻对{stock_name}股价的情绪影响：\n\n标题：{title}\n"
    if content:
        prompt += f"内容：{content[:300]}\n"
    prompt += "\n请输出JSON格式的情绪评分。"
    return prompt


# ═══════════════════════════════════════════════════════════
#  LLM 调用
# ═══════════════════════════════════════════════════════════

class DeepSeekClient:
    """DeepSeek API 客户端（自动重试、错误处理）"""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
            "Content-Type": "application/json",
        })
        self.last_req_time = 0.0

    def _rate_limit(self):
        """速率控制"""
        elapsed = time.time() - self.last_req_time
        if elapsed < BATCH_INTERVAL:
            time.sleep(BATCH_INTERVAL - elapsed)
        self.last_req_time = time.time()

    def analyze_sentiment(self, title: str, content: str = '', stock_name: str = '', max_retries: int = 3) -> Optional[Dict]:
        """分析单条新闻情绪，返回 {"score": float, "label": str, "reasoning": str}"""
        self._rate_limit()

        prompt = build_analysis_prompt(title, content, stock_name)
        payload = {
            "model": DEEPSEEK_MODEL,
            "messages": [
                {"role": "system", "content": SENTIMENT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,   # 低温度保证一致性
            "max_tokens": 200,
        }

        for attempt in range(max_retries):
            try:
                resp = self.session.post(DEEPSEEK_API_URL, json=payload, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                content = data['choices'][0]['message']['content'].strip()

                # 提取 JSON（处理可能的 markdown 包裹）
                json_match = re.search(r'\{[^{}]*"score"[^{}]*\}', content, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                    # 确保字段存在
                    if 'reasoning' not in result and 'reason' in result:
                        result['reasoning'] = result['reason']
                    return {
                        'score': max(-1.0, min(1.0, float(result.get('score', 0)))),
                        'label': result.get('label', 'neutral'),
                        'reasoning': result.get('reasoning', result.get('reason', ''))[:100],
                    }
                else:
                    # 尝试整段解析
                    result = json.loads(content)
                    return {
                        'score': max(-1.0, min(1.0, float(result.get('score', 0)))),
                        'label': result.get('label', 'neutral'),
                        'reasoning': result.get('reasoning', result.get('reason', ''))[:100],
                    }
            except json.JSONDecodeError:
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return None
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                print(f"      [WARN] LLM调用失败({attempt+1}次): {e}")
                return None
        return None


# ═══════════════════════════════════════════════════════════
#  缓存管理
# ═══════════════════════════════════════════════════════════

def get_cache_path(symbol_code: str) -> Path:
    """获取情绪缓存路径"""
    # 支持多种输入格式
    sym = symbol_code.replace('.', '_')
    if '_SH' not in sym and '_SZ' not in sym and '_HK' not in sym:
        # 尝试从 stock_pool 推断
        sym = guess_cache_filename(symbol_code)
    return LLM_CACHE_DIR / sym


def guess_cache_filename(code: str) -> str:
    """根据股票代码猜测缓存文件名"""
    code = code.replace('.SH', '').replace('.SZ', '').replace('.HK', '').replace('.BJ', '')
    if code.startswith(('60', '688')):
        return f"{code}_SH.json"
    elif code.startswith(('00', '30', '01')):
        return f"{code}_SZ.json"
    return f"{code}_SH.json"


def load_existing_cache(symbol_code: str) -> Dict:
    """加载已有的情绪缓存"""
    cache_path = get_cache_path(symbol_code)
    if cache_path.exists():
        try:
            with open(cache_path, encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return {}


def save_cache(symbol_code: str, cache_data: Dict):
    """保存情绪缓存（增量写入）"""
    cache_path = get_cache_path(symbol_code)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # 按 score 排序输出（便于阅读）
    sorted_data = dict(sorted(cache_data.items(), key=lambda x: x[1].get('score', 0), reverse=True))
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(sorted_data, f, indent=2, ensure_ascii=False, default=str)


def cache_key(title: str) -> str:
    """生成缓存键（与 src/llm_sentiment_tower.py 保持一致）"""
    return hashlib.md5(title[:80].encode()).hexdigest()


# ═══════════════════════════════════════════════════════════
#  主逻辑
# ═══════════════════════════════════════════════════════════

def load_stock_pool() -> List[Dict]:
    with open(STOCK_POOL_PATH, encoding='utf-8') as f:
        data = json.load(f)
    return data.get('watchlist', [])


def load_news_for_stock(code: str) -> List[Dict]:
    """加载某只股票的新闻（优先从 snapshots 读取）"""
    # 尝试从 snapshots 读取
    fname = guess_cache_filename(code)
    snapshot_path = SNAPSHOT_DIR / fname
    if snapshot_path.exists():
        try:
            with open(snapshot_path, encoding='utf-8') as f:
                data = json.load(f)
            return data.get('news', [])
        except:
            pass
    return []


def analyze_stock(stock: Dict, client: DeepSeekClient, resume: bool = True, force: bool = False) -> Dict:
    """分析单只股票的所有新闻"""
    code = stock['symbol']
    name = stock.get('name', '')

    # 确定缓存路径并加载已有缓存
    cache_fname = guess_cache_filename(code)
    cache_path = LLM_CACHE_DIR / cache_fname
    existing_cache = load_existing_cache(code) if not force else {}

    # 加载新闻
    news_list = load_news_for_stock(code)
    if not news_list:
        return {'symbol': code, 'name': name, 'status': 'no_news', 'total_news': 0, 'new_analyzed': 0}

    total = len(news_list)
    analyzed = 0
    skipped = 0
    failed = 0
    cache_updated = dict(existing_cache)

    print(f"    📰 {total} 条新闻, 已有缓存 {len(existing_cache)} 条")

    for idx, news in enumerate(news_list):
        title = news.get('title', '')
        if not title:
            continue

        key = cache_key(title)

        # 检查是否已缓存
        if not force and key in existing_cache:
            skipped += 1
            continue

        content = news.get('content', '')
        result = client.analyze_sentiment(title, content, stock_name=name)

        if result:
            cache_updated[key] = {
                'score': result['score'],
                'reason': result['reasoning'],
                'title': title[:120],
            }
            analyzed += 1
        else:
            failed += 1
            # fallback: 简单关键词打分
            fallback_score = simple_fallback_score(title, content)
            cache_updated[key] = {
                'score': fallback_score,
                'reason': 'LLM分析失败，使用关键词备选',
                'title': title[:120],
            }
            analyzed += 1

        # 进度显示
        if (idx + 1) % 5 == 0 or idx == total - 1:
            print(f"      [{idx+1}/{total}] 分析 {analyzed} 条, 跳过 {skipped}, 失败 {failed}", end='\r')

        # 每分析5条保存一次，防止丢失
        if analyzed > 0 and analyzed % 5 == 0:
            save_cache(code, cache_updated)

    print()  # 换行

    # 最终保存
    save_cache(code, cache_updated)
    cache_file = guess_cache_filename(code)
    print(f"    💾 已保存 {len(cache_updated)} 条缓存 → {cache_file}")

    return {
        'symbol': code,
        'name': name,
        'status': 'done',
        'total_news': total,
        'new_analyzed': analyzed,
        'skipped': skipped,
        'failed': failed,
        'cache_size': len(cache_updated),
    }


def simple_fallback_score(title: str, content: str = '') -> float:
    """简单关键词备选打分"""
    text = (title + ' ' + content).lower()
    positive_kw = ['增长', '上涨', '突破', '创新高', '利好', '回购', '中标', '分红',
                   '超预期', '扭亏', '预增', '预盈', '大增', '复苏', '回暖', '政策扶持',
                   '研发成功', '订单增长', '签约', '涨停']
    negative_kw = ['亏损', '减持', '退市', '立案', '调查', '处罚', '违约', '暴跌',
                   '跌停', '预亏', '预减', '大减', '疲软', '衰退', '停产', '裁员', '爆仓']
    pos = sum(1 for kw in positive_kw if kw in text)
    neg = sum(1 for kw in negative_kw if kw in text)
    total = pos + neg
    if total == 0:
        return 0.0
    return round((pos - neg) / total, 2)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='批量LLM情绪分析')
    parser.add_argument('--resume', action='store_true', default=True, help='跳过已有缓存的新闻（默认）')
    parser.add_argument('--no-resume', action='store_true', help='不跳过，重新分析所有')
    parser.add_argument('--symbol', type=str, default='', help='只分析单只股票')
    parser.add_argument('--max', type=int, default=0, help='最多处理N只股票')
    parser.add_argument('--force', action='store_true', help='强制重新分析所有（覆盖缓存）')
    args = parser.parse_args()

    LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 如果指定了 --no-resume，则 resume=False
    resume = args.resume and not args.no_resume

    pool = load_stock_pool()
    print(f"📊 股票池共 {len(pool)} 只股票")
    if args.symbol:
        pool = [s for s in pool if s['symbol'] == args.symbol]
        if not pool:
            # 也可能是完整 code
            code = args.symbol.replace('.SH','').replace('.SZ','')
            pool = [s for s in load_stock_pool() if s['symbol'] == code]
        if not pool:
            print(f"❌ 未找到股票 {args.symbol}")
            return
        print(f"🎯 单只模式: {pool[0]['symbol']} {pool[0].get('name', '')}")
    if args.max and args.max < len(pool):
        pool = pool[:args.max]
        print(f"🔢 限制模式: 前 {args.max} 只")

    if args.force:
        print("⚡ 强制模式: 将重新分析所有新闻")
    elif not resume:
        print("🔄 全量模式: 分析所有新闻（不跳过）")
    else:
        print("⏭  Resume模式: 跳过已有缓存的新闻")

    client = DeepSeekClient()
    results = {'success': 0, 'no_news': 0, 'failed': 0, 'total_analyzed': 0, 'total_skipped': 0, 'details': []}

    for i, stock in enumerate(pool, 1):
        code = stock['symbol']
        name = stock.get('name', '')
        print(f"\n[{i}/{len(pool)}] [{code}] {name}")

        try:
            result = analyze_stock(stock, client, resume=resume, force=args.force)
            results['details'].append(result)
            if result['status'] == 'done':
                results['success'] += 1
                results['total_analyzed'] += result.get('new_analyzed', 0)
                results['total_skipped'] += result.get('skipped', 0)
            elif result['status'] == 'no_news':
                results['no_news'] += 1
        except Exception as e:
            print(f"    ❌ 失败: {e}")
            import traceback; traceback.print_exc()
            results['failed'] += 1
            results['details'].append({'symbol': code, 'name': name, 'status': 'failed', 'error': str(e)})

    # 保存汇总
    results['total_stocks'] = len(pool)
    results['run_time'] = datetime.now().isoformat()
    summary_path = LLM_CACHE_DIR / 'batch_llm_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n{'='*50}")
    print(f"✅ 批量情绪分析完成!")
    print(f"   成功: {results['success']} | 无新闻: {results['no_news']} | 失败: {results['failed']}")
    print(f"   新分析: {results['total_analyzed']} 条 | 跳过: {results['total_skipped']} 条")
    print(f"   汇总: {summary_path}")


if __name__ == '__main__':
    main()
