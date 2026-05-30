#!/usr/bin/env python3
"""
选股脚本 — 全池扫描，基于四塔模型选出所有 BUY 信号股票
按综合评分排序，输出推荐买入列表
"""

import sys
import os
import json
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.predictor import StockPredictor
import numpy as np


def load_pool(pool_path: str = None):
    """加载股票池"""
    if pool_path is None:
        pool_path = Path(__file__).parent / 'stock_pool.json'
    
    with open(pool_path, 'r') as f:
        pool = json.load(f)
    
    symbols = []
    # focused
    for s in pool.get('focused', []):
        sym = s['symbol']
        # 转换格式 SZ301308 → 301308.SZ
        if sym.startswith('SZ'):
            symbols.append(f"{sym[2:]}.SZ")
        elif sym.startswith('SH'):
            symbols.append(f"{sym[2:]}.SH")
        else:
            symbols.append(sym)
    
    # watchlist
    for s in pool.get('watchlist', []):
        sym = s['symbol']
        if isinstance(sym, str) and sym.isdigit():
            if sym.startswith(('60','68')):
                symbols.append(f"{sym}.SH")
            elif sym.startswith(('00','30')):
                symbols.append(f"{sym}.SZ")
        elif '.' in sym:
            symbols.append(sym)
    
    return sorted(set(symbols))


def extract_scalar(val):
    """安全提取标量值"""
    if val is None:
        return 0.0
    if isinstance(val, (int, float, np.floating)):
        return float(val)
    if hasattr(val, '__iter__') and not isinstance(val, str):
        try:
            return float(val[0]) if len(val) > 0 else 0.0
        except:
            pass
    try:
        return float(val)
    except:
        return 0.0


def compute_score(signal, confidence, tower_signals, fused_score):
    """
    综合评分: 综合考虑信号、置信度、塔一致性、融合得分
    
    score = fused_score * 0.5 + confidence * 0.3 + tower_agreement * 0.2
    范围 [-1, 1]，越高越好
    """
    # 塔一致性
    directions = []
    for key in ['sequence', 'factor', 'sentiment', 'transformer']:
        val = tower_signals.get(key, 0)
        v = extract_scalar(val)
        if v > 0:
            directions.append(1)
        elif v < 0:
            directions.append(-1)
        else:
            directions.append(0)
    
    agreement = sum(directions) / max(len(directions), 1)  # -1 到 1
    conf = extract_scalar(confidence)
    fs = extract_scalar(fused_score)
    
    # BUY权重: 融合得分 50% + 置信度 30% + 塔一致性 20%
    score = fs * 0.5 + conf * 0.3 + agreement * 0.2
    
    # 非BUY信号惩罚
    if signal == 'SELL':
        score -= 1.0
    elif signal == 'HOLD':
        score -= 0.3
    
    return score, agreement


def screen_stocks(pool_path: str = None, min_confidence: float = 0.35):
    """
    全池扫描选股
    
    Args:
        pool_path: 股票池路径
        min_confidence: 最低置信度阈值（BUY信号的最低要求）
    
    Returns:
        list of dict: 按综合评分排序的股票列表
    """
    symbols = load_pool(pool_path)
    total = len(symbols)
    
    print(f"🔍 开始扫描 {total} 只股票...")
    print(f"📅 扫描日期: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"📊 最低置信度: {min_confidence}")
    print("=" * 70)
    
    p = StockPredictor(verbose=False)
    results = []
    errors = []
    
    for i, sym in enumerate(symbols):
        try:
            r = p.predict(sym, use_multi_agent=False)
            
            # 提取塔信号
            tower_signals = {
                'sequence': extract_scalar(r.sequence_prediction),
                'factor': extract_scalar(r.factor_signal),
                'sentiment': extract_scalar(r.sentiment_signal),
                'transformer': extract_scalar(r.transformer_signal),
            }
            
            conf = extract_scalar(r.confidence)
            fused = extract_scalar(r.fused_score) if hasattr(r, 'fused_score') else 0
            score, agreement = compute_score(r.signal, conf, tower_signals, fused)
            
            # 计算看多塔数
            buy_towers = sum(1 for v in tower_signals.values() if v > 0)
            sell_towers = sum(1 for v in tower_signals.values() if v < 0)
            
            results.append({
                'symbol': r.symbol if hasattr(r, 'symbol') else sym,
                'signal': r.signal,
                'confidence': conf,
                'fused_score': fused,
                'composite_score': score,
                'tower_agreement': agreement,
                'buy_towers': buy_towers,
                'sell_towers': sell_towers,
                'seq_signal': tower_signals['sequence'],
                'fac_signal': tower_signals['factor'],
                'trans_signal': tower_signals['transformer'],
                'sent_signal': tower_signals['sentiment'],
            })
            
            # 进度
            if (i + 1) % 10 == 0:
                print(f"  进度: {i+1}/{total} ({100*(i+1)/total:.0f}%)")
                
        except Exception as e:
            errors.append((sym, str(e)[:80]))
            if (i + 1) % 10 == 0:
                print(f"  进度: {i+1}/{total} ({100*(i+1)/total:.0f}%), 错误: {len(errors)}")
    
    print(f"\n✅ 扫描完成! 成功: {len(results)}, 错误: {len(errors)}")
    
    # 筛选 BUY 信号
    buy_list = [r for r in results if r['signal'] == 'BUY' and r['confidence'] >= min_confidence]
    buy_list.sort(key=lambda x: x['composite_score'], reverse=True)
    
    hold_list = [r for r in results if r['signal'] == 'HOLD' and r['confidence'] >= 0.6]
    hold_list.sort(key=lambda x: x['composite_score'], reverse=True)
    
    sell_list = [r for r in results if r['signal'] == 'SELL']
    
    return {
        'buy': buy_list,
        'hold_watch': hold_list,
        'sell': sell_list,
        'all': results,
        'errors': errors,
        'total': total,
    }


def print_report(result):
    """打印选股报告"""
    print("\n" + "=" * 70)
    print("📊 选股报告")
    print("=" * 70)
    
    buy = result['buy']
    hold = result['hold_watch']
    sell = result['sell']
    
    print(f"\n🟢 BUY 信号 ({len(buy)} 只):")
    if buy:
        print(f"{'排名':<4} {'代码':<12} {'信度':<6} {'综合':<6} {'看多塔':<6} {'Seq':<8} {'Fac':<8} {'Trans':<8} {'Sent':<8}")
        print("-" * 75)
        for i, r in enumerate(buy):
            seq = f"{r['seq_signal']:.2f}" if abs(r['seq_signal']) < 100 else f"{r['seq_signal']:.1f}"
            print(f"{i+1:<4} {r['symbol']:<12} {r['confidence']:.2f}  {r['composite_score']:.3f}  "
                  f"{r['buy_towers']}/4{'' :<2} {seq:<8} {r['fac_signal']:+.2f}  "
                  f"{r['trans_signal']:+.2f}   {r['sent_signal']:+.2f}")
    else:
        print("  (无符合条件的BUY信号)")
    
    print(f"\n🟡 HOLD 高置信度 ({len(hold)} 只，可关注):")
    if hold:
        for r in hold[:5]:
            print(f"  {r['symbol']:<12} conf={r['confidence']:.2f} score={r['composite_score']:.3f} "
                  f"看多塔={r['buy_towers']}/4")
    else:
        print("  (无)")
    
    print(f"\n🔴 SELL 信号 ({len(sell)} 只):")
    if sell:
        sell_names = [r['symbol'] for r in sell[:10]]
        print(f"  {', '.join(sell_names)}{'...' if len(sell) > 10 else ''}")
    
    if result['errors']:
        print(f"\n⚠️ 扫描错误 ({len(result['errors'])} 只):")
        for sym, err in result['errors'][:5]:
            print(f"  {sym}: {err}")
    
    print(f"\n📊 汇总: BUY {len(buy)} | HOLD {len(result['all']) - len(buy) - len(sell)} | SELL {len(sell)} | 总计 {result['total']}")
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def save_results(result, output_path: str = None):
    """保存结果到 JSON"""
    if output_path is None:
        output_path = Path(__file__).parent / 'screener_results.json'
    
    # 转换 numpy 类型
    def convert(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj
    
    output = {
        'scan_date': datetime.now().isoformat(),
        'summary': {
            'total': result['total'],
            'buy': len(result['buy']),
            'sell': len(result['sell']),
            'hold': result['total'] - len(result['buy']) - len(result['sell']),
            'errors': len(result['errors']),
        },
        'buy_recommendations': convert(result['buy']),
        'hold_watch': convert(result['hold_watch']),
        'errors': result['errors'],
    }
    
    with open(output_path, 'w') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 结果已保存: {output_path}")
    return output_path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='股票选股扫描')
    parser.add_argument('--min-conf', type=float, default=0.35, help='最低置信度 (默认0.35)')
    parser.add_argument('--save', action='store_true', default=True, help='保存结果')
    parser.add_argument('--output', type=str, default=None, help='输出文件路径')
    args = parser.parse_args()
    
    print("🦐 SQP 选股扫描器 v1.0")
    result = screen_stocks(min_confidence=args.min_conf)
    print_report(result)
    
    if args.save:
        save_results(result, args.output)
    
    # 返回码
    if result['errors']:
        print(f"\n⚠️ {len(result['errors'])} 只股票扫描失败")
