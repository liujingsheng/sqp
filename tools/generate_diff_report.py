#!/usr/bin/env python3
"""
generate_diff_report.py — 生成情绪更新前后差异报告
对比每个股票的新闻情绪分布（正面/中性/负面比例），输出 diff_report.json
"""
import json, os, hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, List

PROJECT_ROOT = Path(__file__).parent.parent
SNAPSHOT_DIR = PROJECT_ROOT / 'data' / 'news_snapshots'
LLM_CACHE_DIR = PROJECT_ROOT / 'data' / 'llm_sentiment'

# 原始20只股票（用于before/after对比）
ORIGINAL_20 = ['600028', '600519', '600489', '600582', '600048', '600570', '600600',
               '600161', '600436', '600547', '600690', '000333', '000729', '000858',
               '002415', '002475', '002507', '002714', '601318', '688981']

def classify(score: float) -> str:
    if score > 0.1:
        return 'positive'
    elif score < -0.1:
        return 'negative'
    return 'neutral'

def analyze_stock(stock_code: str, stock_name: str, cache_data: Dict, news_count: int) -> Dict:
    scores = [v.get('score', 0) for v in cache_data.values()]
    if not scores:
        return {
            'code': stock_code, 'name': stock_name, 'news_count': news_count,
            'cache_entries': 0, 'avg_score': 0, 'positive': 0, 'neutral': 0, 'negative': 0,
            'pos_ratio': 0, 'neu_ratio': 0, 'neg_ratio': 0, 'max_score': 0, 'min_score': 0
        }
    pos = sum(1 for s in scores if classify(s) == 'positive')
    neg = sum(1 for s in scores if classify(s) == 'negative')
    neu = len(scores) - pos - neg
    return {
        'code': stock_code,
        'name': stock_name,
        'news_count': news_count,
        'cache_entries': len(scores),
        'avg_score': round(sum(scores) / len(scores), 3),
        'positive': pos,
        'neutral': neu,
        'negative': neg,
        'pos_ratio': round(pos / len(scores), 3),
        'neu_ratio': round(neu / len(scores), 3),
        'neg_ratio': round(neg / len(scores), 3),
        'max_score': max(scores),
        'min_score': min(scores),
    }

def main():
    # Load snapshot index
    snapshots = {}
    for f in os.listdir(SNAPSHOT_DIR):
        if 'summary' in f or not f.endswith('.json'): continue
        with open(os.path.join(SNAPSHOT_DIR, f)) as fh:
            snap = json.load(fh)
        snapshots[snap.get('code', '')] = snap

    # Analyze all stocks
    stock_results = []
    overall_scores = []
    overall_pos = overall_neu = overall_neg = 0

    for code, snap in sorted(snapshots.items()):
        fname = snap['symbol'].replace('.', '_') + '.json'
        cache_file = LLM_CACHE_DIR / fname
        if not cache_file.exists():
            continue
        with open(cache_file) as fh:
            cache_data = json.load(fh)
        
        result = analyze_stock(code, snap.get('name', ''), cache_data, snap.get('news_count', 0))
        stock_results.append(result)
        overall_scores.extend([v.get('score', 0) for v in cache_data.values()])
        overall_pos += result['positive']
        overall_neu += result['neutral']
        overall_neg += result['negative']

    # Overall stats
    total = overall_pos + overall_neu + overall_neg
    overall_avg = round(sum(overall_scores) / len(overall_scores), 3) if overall_scores else 0

    # Since we don't have a clean "before" snapshot, we estimate "before" sentiment
    # for the original 20 stocks by looking at their original cache data.
    # The "after" is the current state with new news entries added.
    # We compare original 20 stocks' cache size before vs after.
    
    before_after_comparison = []
    for result in stock_results:
        if result['code'] in ORIGINAL_20:
            # Estimate "before" from the original entries (titles from older news)
            fname = None
            for s in snapshots.values():
                if s.get('code') == result['code']:
                    fname = s['symbol'].replace('.', '_') + '.json'
                    break
            if fname:
                cache_file = LLM_CACHE_DIR / fname
                with open(cache_file) as fh:
                    current_cache = json.load(fh)
                # Get news titles from snapshot
                snap = snapshots.get(result['code'], {})
                news_titles = set()
                for n in snap.get('news', []):
                    key = hashlib.md5(n.get('title','')[:80].encode()).hexdigest()
                    news_titles.add(key)
                
                # Entries matching current news = "after" entries
                # Entries not matching current news = "before" (older) entries
                before_entries = {k: v for k, v in current_cache.items() if k not in news_titles}
                after_entries = {k: v for k, v in current_cache.items() if k in news_titles}
                
                before_result = analyze_stock(result['code'], result['name'], before_entries, 0)
                after_result = analyze_stock(result['code'], result['name'], after_entries, result['news_count'])
                
                before_after_comparison.append({
                    'code': result['code'],
                    'name': result['name'],
                    'before': {
                        'entries': len(before_entries),
                        'avg_score': before_result['avg_score'],
                        'pos_ratio': before_result['pos_ratio'],
                        'neu_ratio': before_result['neu_ratio'],
                        'neg_ratio': before_result['neg_ratio'],
                    },
                    'after': {
                        'entries': len(after_entries),
                        'avg_score': after_result['avg_score'],
                        'pos_ratio': after_result['pos_ratio'],
                        'neu_ratio': after_result['neu_ratio'],
                        'neg_ratio': after_result['neg_ratio'],
                    },
                    'change': {
                        'avg_score_delta': round(after_result['avg_score'] - before_result['avg_score'], 3),
                        'pos_delta': round(after_result['pos_ratio'] - before_result['pos_ratio'], 3),
                    }
                })

    # Top/bottom stocks by sentiment
    top_positive = sorted(stock_results, key=lambda x: x['avg_score'], reverse=True)[:5]
    top_negative = sorted(stock_results, key=lambda x: x['avg_score'])[:5]

    report = {
        'report_time': datetime.now().isoformat(),
        'summary': {
            'total_stocks': len(stock_results),
            'total_cache_entries': len(overall_scores),
            'total_news_items': sum(r['news_count'] for r in stock_results),
            'overall_avg_score': overall_avg,
            'overall_distribution': {
                'positive': overall_pos,
                'positive_ratio': round(overall_pos / total, 3) if total else 0,
                'neutral': overall_neu,
                'neutral_ratio': round(overall_neu / total, 3) if total else 0,
                'negative': overall_neg,
                'negative_ratio': round(overall_neg / total, 3) if total else 0,
            }
        },
        'top_positive_stocks': [
            {'code': s['code'], 'name': s['name'], 'avg_score': s['avg_score'], 'pos_ratio': s['pos_ratio']}
            for s in top_positive
        ],
        'top_negative_stocks': [
            {'code': s['code'], 'name': s['name'], 'avg_score': s['avg_score'], 'neg_ratio': s['neg_ratio']}
            for s in top_negative
        ],
        'before_after_comparison': before_after_comparison,
        'all_stocks': stock_results,
    }

    # Save report
    report_path = LLM_CACHE_DIR / 'diff_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    # Print summary
    print(f"📊 差异报告生成完毕 → {report_path}")
    print(f"\n{'='*50}")
    print(f"📈 全局情绪概览")
    print(f"{'='*50}")
    print(f"  总股票数: {report['summary']['total_stocks']}")
    print(f"  总缓存条目: {report['summary']['total_cache_entries']}")
    print(f"  总新闻数: {report['summary']['total_news_items']}")
    print(f"  平均情绪分: {report['summary']['overall_avg_score']:.3f}")
    d = report['summary']['overall_distribution']
    print(f"  正面: {d['positive']} ({d['positive_ratio']:.1%})")
    print(f"  中性: {d['neutral']} ({d['neutral_ratio']:.1%})")
    print(f"  负面: {d['negative']} ({d['negative_ratio']:.1%})")

    print(f"\n🏆 最正面TOP5:")
    for s in top_positive:
        print(f"  {s['code']} {s['name']}: avg={s['avg_score']:.3f} pos={s['pos_ratio']:.0%}")

    print(f"\n⚠️  最负面TOP5:")
    for s in top_negative:
        print(f"  {s['code']} {s['name']}: avg={s['avg_score']:.3f} neg={s['neg_ratio']:.0%}")

    print(f"\n📋 Before/After对比 (原始20只):")
    for b in before_after_comparison:
        chg = b['change']
        marker = '🟢' if chg['avg_score_delta'] > 0.05 else '🔴' if chg['avg_score_delta'] < -0.05 else '⚪'
        print(f"  {b['code']} {b['name']}:")
        print(f"    Before: avg={b['before']['avg_score']:.3f} pos={b['before']['pos_ratio']:.0%} neg={b['before']['neg_ratio']:.0%} ({b['before']['entries']}条)")
        print(f"    After : avg={b['after']['avg_score']:.3f} pos={b['after']['pos_ratio']:.0%} neg={b['after']['neg_ratio']:.0%} ({b['after']['entries']}条)")
        print(f"    {marker} Delta: {chg['avg_score_delta']:+.3f}")

    return report


if __name__ == '__main__':
    main()
