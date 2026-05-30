#!/usr/bin/env python3
"""
多Agent辩论预测系统 - 子Agent直接辩论达成共识

架构:
  股票量化分析经理 - 发起并主持辩论
    └── 辩论主席 (DebateChair) - 收集各Agent初始观点，组织辩论轮
         ├── 时序短线员   ─┐
         ├── 时序中线员   ─┤ 同维辩论后
         ├── 时序长线员   ─┘ 给出时序共识
         ├── 因子分析员
         ├── Transformer分析员  
         └── 情绪分析员
              │
              ├── 第一轮: 各自独立给出初始判断
              ├── 第二~N轮: LLM作为辩论主席，看到所有Agent意见
              │   让Agent互相质疑、反驳、被说服
              └── 最终轮: 主席根据辩论过程给出最终结论

核心: 辩论轮次中LLM同时扮演所有Agent + 主席，在一次API调用中完成整轮辩论
"""

import sys, os, json, warnings, logging, time
warnings.filterwarnings('ignore')
logging.disable(logging.CRITICAL)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
from collections import Counter

# 复用多Agent系统的数据类
from multi_agent_predictor import (
    AgentOpinion, DirectorReport, QuantManagerDecision,
    SequenceLead, FactorAnalyst, SentimentAnalyst, TransformerAnalyst
)
from sequence_tower import SequenceTower

BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / 'models'


def _load_llm_config():
    with open('/Users/liujingsheng/.openclaw/agents/main/agent/models.json') as f:
        config = json.load(f)
    tencent = config['providers']['tencent-tokenhub']
    return tencent['baseUrl'] + '/chat/completions', tencent['apiKey']


def _call_llm_flash(prompt: str, max_tokens: int = 2000, temperature: float = 0.3, retries: int = 2) -> str:
    """调用 Hy3 (Tencent TokenHub) - 用于子Agent辩论"""
    api_url, api_key = _load_llm_config()
    import urllib.request
    for attempt in range(retries + 1):
        try:
            data = json.dumps({
                "model": "hy3-preview",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens
            }).encode()
            req = urllib.request.Request(api_url, data=data,
                headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'})
            resp = urllib.request.urlopen(req, timeout=90)
            result = json.loads(resp.read())
            content = result['choices'][0]['message']['content']
            if content and len(content) > 10:
                return content
            if attempt < retries:
                time.sleep(2)
        except Exception as e:
            if attempt < retries:
                time.sleep(3)
            else:
                raise
    return ""


def _call_llm_pro(prompt: str, max_tokens: int = 600, temperature: float = 0.1, retries: int = 2) -> str:
    """调用 Hy3 (Tencent TokenHub) - 用于主席最终裁决"""
    api_url, api_key = _load_llm_config()
    import urllib.request
    for attempt in range(retries + 1):
        try:
            data = json.dumps({
                "model": "hy3-preview",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens
            }).encode()
            req = urllib.request.Request(api_url, data=data,
                headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'})
            resp = urllib.request.urlopen(req, timeout=90)
            result = json.loads(resp.read())
            content = result['choices'][0]['message']['content']
            if content and len(content) > 10:
                return content
            if attempt < retries:
                time.sleep(2)
        except Exception as e:
            if attempt < retries:
                time.sleep(3)
            else:
                raise
    return ""


def _call_llm(prompt: str, max_tokens: int = 2000, temperature: float = 0.3, retries: int = 2) -> str:
    """调用 Hy3 (Tencent TokenHub) - 用于子Agent辩论"""
    return _call_llm_flash(prompt, max_tokens, temperature, retries)


def _extract_json(text: str) -> dict:
    """从LLM回复中提取JSON，支持嵌套"""
    import re
    # 找到第一个{和最后一个}
    start = text.find('{')
    end = text.rfind('}')
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end+1])
        except:
            pass
    # 尝试正则匹配
    m = re.search(r'\{[\s\S]*\}', text)
    if m:
        try:
            return json.loads(m.group())
        except:
            pass
    # 逐行修复常见错误（尾部逗号等）
    cleaned = re.sub(r',\s*}', '}', text[start:end+1])
    cleaned = re.sub(r',\s*]', ']', cleaned)
    try:
        return json.loads(cleaned)
    except:
        pass
    return {}


# ============================================================
# 数据提取：构建各Agent的原始数据供辩论使用
# ============================================================

def extract_agent_data(symbol: str, price_df: pd.DataFrame, news_list: list = None) -> dict:
    """提取所有Agent需要的原始数据"""
    from sequence_tower import SequenceTower
    from factor_tower import FactorTower
    from llm_sentiment_tower import LLMSentimentTower
    from transformer_tower_pytorch import TransformerTowerPyTorch
    
    code = symbol.replace('.SH', '').replace('.SZ', '')
    close = price_df['close'].values
    volume = price_df['volume'].values if 'volume' in price_df.columns else np.ones(len(close))
    n = len(close)
    current = float(close[-1])
    
    result = {
        'symbol': symbol,
        'current_price': current,
        'price_summary': {}
    }
    
    # === 价格概况 ===
    result['price_summary'] = {
        'current': current,
        'ret_1d': float((close[-1] - close[-2]) / close[-2]) if n >= 2 else 0,
        'ret_5d': float((close[-1] - close[-6]) / close[-6]) if n >= 6 else 0,
        'ret_20d': float((close[-1] - close[-21]) / close[-21]) if n >= 21 else 0,
        'ret_60d': float((close[-1] - close[-61]) / close[-61]) if n >= 61 else 0,
        'ret_120d': float((close[-1] - close[-121]) / close[-121]) if n >= 121 else 0,
        'ret_250d': float((close[-1] - close[-251]) / close[-251]) if n >= 251 else 0,
    }
    result['price_summary']['ma5'] = float(np.mean(close[-5:])) if n >= 5 else current
    result['price_summary']['ma20'] = float(np.mean(close[-20:])) if n >= 20 else current
    result['price_summary']['ma60'] = float(np.mean(close[-60:])) if n >= 60 else current
    
    # === 时序塔数据 ===
    seq_trained = False
    try:
        seq = SequenceTower(sequence_length=60, forecast_horizon=1, feature_size=48)
        seq_path = MODEL_DIR / f'{code}_sequence.pth'
        if seq_path.exists():
            seq.load(str(seq_path))
            seq_trained = seq.is_trained
            if seq.is_trained:
                preds, conf = seq.predict(price_df)
                # predict返回(价格预测数组, 置信度)
                if isinstance(preds, (np.ndarray, list)) and len(preds) > 0:
                    pred_price = float(np.mean(preds))
                else:
                    pred_price = float(preds) if preds else current
                ret_expected = (pred_price - current) / current
                prob_up = 1.0 / (1.0 + np.exp(-ret_expected * 50))  # 映射到概率
                result['sequence'] = {
                    'pred_price': round(pred_price, 2),
                    'ret_expected': round(ret_expected, 4),
                    'prob_up': round(float(prob_up), 3),
                    'signal': 'BUY' if ret_expected > 0.01 else ('SELL' if ret_expected < -0.01 else 'HOLD'),
                    'confidence': round(float(conf), 3) if conf else 0.5,
                }
    except Exception as e:
        result['sequence'] = {'signal': 'HOLD', 'note': f's{seq_trained} {e}'[:60]}
        print(f'[DEBUG sequence exception] {e}')
    
    # === 因子塔数据 ===
    try:
        fac = FactorTower()
        # 计算关键因子 (使用astype确保numpy安全)
        c20 = close[-21:].astype(np.float64)
        delta = np.diff(c20)
        gain = float(delta[delta > 0].sum()) if len(delta[delta > 0]) > 0 else 0.0
        loss = float(-delta[delta < 0].sum()) if len(delta[delta < 0]) > 0 else 1e-10
        rsi = 100 - (100 / (1 + gain / max(loss, 1e-10)))
        
        rets = np.diff(c20) / (c20[:-1] + 1e-10)
        vol = float(np.std(rets) * np.sqrt(252))
        
        vol_col = price_df['volume'].values.astype(np.float64) if 'volume' in price_df.columns else np.ones(len(close))
        vol_ratio = float(np.mean(vol_col[-5:]) / max(np.mean(vol_col[-20:]), 1e-10))
        
        up_days = sum(1 for i in range(1, min(21, n)) if close[-i] > close[-i-1])
        down_days = min(20, n-1) - up_days
        
        result['factor'] = {
            'rsi': round(rsi, 1),
            'volatility': round(vol, 3),
            'vol_ratio': round(vol_ratio, 2),
            'up_days_20': up_days,
            'down_days_20': down_days,
            'ma20_position': round(float((close[-1] - np.mean(c20[:-1])) / max(np.mean(c20[:-1]), 1e-10)), 3),
            'ma60_position': round(float((close[-1] - np.mean(close[-60:])) / max(np.mean(close[-60:]), 1e-10)), 3) if n >= 60 else 0,
        }
    except Exception as e:
        result['factor'] = {'note': f'因子计算失败: {str(e)[:80]}'}
    
    # === Transformer塔数据 ===
    try:
        from transformer_tower_pytorch import TransformerTowerPyTorch as TTP
        trans_path = MODEL_DIR / f'transformer_pytorch_{code}.pth'
        if trans_path.exists():
            trans = TTP(
                d_model=64, num_heads=4, num_layers=3,
                d_ff=256, dropout=0.1,
                sequence_length=60, forecast_horizon=5, feature_size=48
            )
            trans.load_model(str(trans_path))
            if trans.is_trained:
                signal_val, prob, _ = trans.predict(price_df)
                result['transformer'] = {
                    'signal_val': float(signal_val),
                    'prob_up': float(prob),
                    'direction': 'bullish' if signal_val > 0 else 'bearish',
                    'confidence': float(prob),
                }
    except Exception as e:
        result['transformer'] = {'note': str(e)[:60]}
    
    # === 情绪数据 ===
    # === 情绪数据 (强制聚合新闻) ===
    news_items = []
    try:
        from news_aggregator import NewsAggregator
        agg = NewsAggregator()
        news_result = agg.fetch_all(symbol.replace('.SH','').replace('.SZ',''), code)
        # 转换为文本
        news_text = agg.to_prompt_text(news_result, max_items=20)
        # 提取标题列表
        all_titles = []
        for key in ['announcements', 'stock_news', 'industry_news', 'macro_news']:
            for item in news_result.get(key, [])[:5]:
                all_titles.append(item.get('title', '')[:80])
        news_items = all_titles[:15] if all_titles else [news_text[:200]]
        result['news'] = news_items
        result['news_full'] = news_text[:2000]  # 完整新闻文本供LLM分析
    except Exception as e:
        # 降级: 用传入的news_list
        if news_list and len(news_list) > 0:
            result['news'] = [n.get('title', '')[:80] for n in news_list[:10]]
        else:
            result['news'] = []
    
    return result


# ============================================================
# 记录员 Agent
# ============================================================

class DebateRecorder:
    """
    记录员 - 记录所有对话、回测结果、辩论过程
    
    职责:
    1. 记录每次辩论的完整过程和结果
    2. 记录回测的汇总数据
    3. 生成可读的辩论纪要
    4. 保存到 memory/ 目录供持久化
    """
    
    def __init__(self, workspace_dir: str = None):
        if workspace_dir is None:
            workspace_dir = str(Path(__file__).parent.parent.parent)
        self.log_dir = Path(workspace_dir) / 'memory'
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.debate_log = []
        self.backtest_summary = {}
    
    def record_debate(self, symbol: str, agent_data: dict, 
                       round1_agents: dict, round2_agents: dict,
                       final_result: dict, debate_duration: float):
        """记录一次完整辩论"""
        current = agent_data.get('current_price', 0)
        
        entry = {
            'timestamp': datetime.now().isoformat(),
            'symbol': symbol,
            'price': current,
            'round1': self._summarize_round(round1_agents),
            'round2': self._summarize_round(round2_agents),
            'changed_agents': self._find_changes(round1_agents, round2_agents),
            'final_signal': final_result.get('signal', '?'),
            'final_confidence': final_result.get('confidence', 0),
            'target_price': final_result.get('target_price', 0),
            'stop_loss': final_result.get('stop_loss', 0),
            'reasoning': final_result.get('reasoning', ''),
            'duration_seconds': round(debate_duration, 1),
            'price_summary': agent_data.get('price_summary', {}),
            'factor_data': agent_data.get('factor', {}),
            'model_signals': {
                'sequence': agent_data.get('sequence', {}).get('signal', '?'),
                'transformer': agent_data.get('transformer', {}).get('direction', '?'),
            }
        }
        self.debate_log.append(entry)
        return entry
    
    def record_backtest(self, results: list):
        """记录回测汇总"""
        if not results:
            return
        
        total_ret = sum(r['ret'] for r in results) / len(results)
        wins = sum(1 for r in results if r['ret'] > 0)
        active = sum(1 for r in results if r['trades'] > 0)
        
        sorted_r = sorted(results, key=lambda x: x['ret'], reverse=True)
        
        self.backtest_summary = {
            'timestamp': datetime.now().isoformat(),
            'total_stocks': len(results),
            'avg_return': round(total_ret * 100, 2),
            'win_rate': f"{wins}/{len(results)}",
            'active_stocks': active,
            'top3': [{'symbol': r['s'], 'return': round(r['ret']*100, 2)} for r in sorted_r[:3]],
            'bottom3': [{'symbol': r['s'], 'return': round(r['ret']*100, 2)} for r in sorted_r[-3:]],
        }
    
    def print_debate_minutes(self, entry: dict):
        """打印辩论纪要"""
        print(f"\n{'='*60}")
        print(f"📋 辩论纪要 | {entry['symbol']} @ {entry['price']:.2f}")
        print(f"{'='*60}")
        
        print(f"\n🔍 第一轮 各Agent独立判断:")
        for name, info in entry['round1'].items():
            print(f"  [{name}] {info['signal']:4s} (conf={info['confidence']:.2f}) — {info['reasoning'][:60]}")
        
        if entry['changed_agents']:
            print(f"\n🔄 立场变更:")
            for ch in entry['changed_agents']:
                print(f"  {ch['agent']}: {ch['from']} → {ch['to']} ({ch['reason']})")
        
        print(f"\n🏁 最终裁决: {entry['final_signal']} (conf={entry['final_confidence']:.2f})")
        print(f"  目标价: {entry['target_price']:.2f}  止损: {entry['stop_loss']:.2f}")
        print(f"  理由: {entry['reasoning']}")
        print(f"  耗时: {entry['duration_seconds']:.1f}s")
    
    def print_backtest_summary(self):
        """打印回测汇总"""
        if not self.backtest_summary:
            return
        s = self.backtest_summary
        print(f"\n📊 回测汇总:")
        print(f"  股票: {s['total_stocks']}只  平均收益: {s['avg_return']:+.2f}%")
        print(f"  胜率: {s['win_rate']}  有交易: {s['active_stocks']}")
        print(f"  🟢 最佳: {', '.join(f'{x['symbol']}({x['return']:+.1f}%)' for x in s['top3'])}")
        print(f"  🔴 最差: {', '.join(f'{x['symbol']}({x['return']:+.1f}%)' for x in s['bottom3'])}")
    
    def save_log(self, filename: str = None):
        """保存记录到文件"""
        if filename is None:
            filename = f"debate_log_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
        filepath = self.log_dir / filename
        data = {
            'backtest': self.backtest_summary,
            'debates': self.debate_log,
            'total_debates': len(self.debate_log),
            'generated_at': datetime.now().isoformat(),
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        print(f"📁 记录已保存: {filepath}")
        return str(filepath)
    
    def _summarize_round(self, agents: dict) -> dict:
        """汇总一轮的Agent意见"""
        return {
            name: {
                'signal': op.get('signal', '?'),
                'confidence': op.get('confidence', 0),
                'reasoning': op.get('reasoning', '')[:100]
            }
            for name, op in agents.items()
        }
    
    def _find_changes(self, r1: dict, r2: dict) -> list:
        """找到两轮之间改变立场的Agent"""
        changes = []
        for name in r1:
            if name in r2:
                s1 = r1[name].get('signal', '?')
                s2 = r2[name].get('signal', '?')
                if s1 != s2:
                    changes.append({
                        'agent': name,
                        'from': s1,
                        'to': s2,
                        'reason': r2[name].get('reasoning', '')[:60]
                    })
        return changes


# ============================================================
# 辩论主席 Agent
# ============================================================

class DebateChair:
    """
    辩论主席 - 主持多Agent辩论
    
    流程:
    1. 收集所有子Agent原始数据
    2. 组织第一轮: LLM扮演所有Agent给出初始判断
    3. 组织第二轮: LLM扮演Agent互相辩论反驳
    4. 主席综合辩论过程给出最终判断
    """
    
    def __init__(self, max_rounds: int = 2):
        self.max_rounds = max_rounds
    
    def debate(self, symbol: str, agent_data: dict, 
               verbose: bool = False) -> dict:
        """
        主持辩论并返回最终结论
        
        Returns:
            dict with: signal, confidence, target_price, stop_loss, 
                       debate_log, agent_final_votes, reasoning
        """
        current = agent_data['current_price']
        price_info = agent_data['price_summary']
        
        if verbose:
            print(f'\n{"="*60}')
            print(f'🎯 辩论主席发起辩论: {symbol} @ {current:.2f}')
            print(f'{"="*60}')
        
        # ===== 第一轮: 初始独立判断 =====
        if verbose:
            print(f'\n📋 第一轮: 各Agent独立分析...')
        
        round1_prompt = self._build_round1_prompt(symbol, agent_data)
        if verbose:
            print(f'  prompt长度: {len(round1_prompt)} chars')
        
        t0 = time.time()
        round1_response = _call_llm(round1_prompt, max_tokens=4000)
        if verbose:
            print(f'  LLM耗时: {time.time()-t0:.1f}s')
            print(f'  回复长度: {len(round1_response)} chars')
            if len(round1_response) > 10:
                print(f'  回复开头: {round1_response[:120]}')
        
        # 解析第一轮结果
        round1_agents = self._parse_agent_opinions(round1_response)
        if verbose:
            if not round1_agents and round1_response:
                # 解析失败，显示原始回复帮助诊断
                extracted = _extract_json(round1_response)
                print(f'  ⚠️ 解析失败 extracted_keys={list(extracted.keys())[:5]}')
            for name, op in round1_agents.items():
                print(f'  [{name}] {op.get("signal","?")} conf={op.get("confidence",0):.2f} → {op.get("reasoning","")[:120]}')
        
        # ===== 第二轮: Agent逐个发言辩论 =====
        if verbose:
            print(f'\n⚔️ 第二轮: Agent逐个辩论...')
        
        # 辩论回合：分多轮让Agent互相质疑
        debate_transcript = []  # 完整辩论记录
        current_opinions = round1_agents.copy()
        
        for debate_round in range(2):  # 最多2轮辩论
            if verbose:
                print(f'\n  --- 辩论回合 {debate_round+1} ---')
            
            # 选一对意见不同的Agent互相辩论
            pairs = self._find_debate_pairs(current_opinions)
            if not pairs:
                break
            
            round_transcript = []
            for attacker, defender in pairs[:3]:  # 每轮最多3对辩论
                attack_prompt = self._build_attack_prompt(
                    symbol, attacker, defender, current_opinions, agent_data
                )
                attack_response = _call_llm(attack_prompt, max_tokens=600)
                
                # 解析攻击
                attack_parsed = _extract_json(attack_response)
                attacker_new_sig = attack_parsed.get('signal', current_opinions[attacker].get('signal','?'))
                attacker_new_conf = float(attack_parsed.get('confidence', current_opinions[attacker].get('confidence',0.5)))
                argument = attack_parsed.get('argument', attack_response[:100])
                
                round_transcript.append({
                    'round': debate_round + 1,
                    'attacker': attacker,
                    'defender': defender,
                    'defender_signal': current_opinions[defender].get('signal','?'),
                    'argument': argument,
                })
                
                if verbose:
                    print(f'  [{attacker}] → [{defender}]({current_opinions[defender].get("signal","?")}): {argument[:100]}')
                
                # 更新攻击者立场
                current_opinions[attacker] = {
                    **current_opinions[attacker],
                    'signal': attacker_new_sig,
                    'confidence': attacker_new_conf,
                }
            
            debate_transcript.extend(round_transcript)
        
        # 辩论后最终立场
        round2_agents = current_opinions
        if verbose:
            print(f'\n  辩论后最终立场:')
            for name, op in round2_agents.items():
                prev_sig = round1_agents.get(name, {}).get('signal', '?')
                arrow = '🔄' if op.get('signal') != prev_sig else '  '
                print(f'  {arrow} [{name}] {prev_sig} → {op.get("signal","?")} conf={op.get("confidence",0):.2f}')
        
        # ===== 最终轮: 主席综合决定 =====
        if verbose:
            print(f'\n🏁 最终轮: 主席综合裁决...')
        
        final_prompt = self._build_final_prompt(
            symbol, agent_data, round1_agents, round2_agents,
            json.dumps(round1_agents), json.dumps(debate_transcript)
        )
        
        t0 = time.time()
        final_response = _call_llm_pro(final_prompt, max_tokens=600)
        if verbose:
            print(f'  LLM耗时: {time.time()-t0:.1f}s')
        
        final = _extract_json(final_response)
        
        signal = final.get('signal', 'HOLD').upper()
        if signal not in ('BUY', 'HOLD', 'SELL'):
            signal = 'HOLD'
        
        confidence = float(final.get('confidence', 0.5))
        target_price = float(final.get('target_price', current))
        stop_loss = float(final.get('stop_loss', current * 0.92))
        
        # 收集最终各Agent投票
        agent_final_votes = {}
        for name, op in round2_agents.items():
            agent_final_votes[name] = op.get('signal', 'HOLD')
        
        reasoning = final.get('reasoning', f'辩论主席最终判断: {signal}')
        debate_process = final.get('debate_summary', '')
        
        if verbose:
            print(f'\n📊 最终裁决: {signal} (conf={confidence:.2f})')
            print(f'  目标价: {target_price:.2f}  止损: {stop_loss:.2f}')
            print(f'  理由: {reasoning}')
            print(f'{"="*60}\n')
        
        return {
            'symbol': symbol,
            'signal': signal,
            'confidence': confidence,
            'target_price': target_price,
            'stop_loss': stop_loss,
            'reasoning': reasoning,
            'debate_process': debate_process,
            'agent_final_votes': agent_final_votes,
            'round1': round1_agents,
            'round2': round2_agents,
            'debate_transcript': debate_transcript,  # 辩论对话记录
        }
    
    def _build_round1_prompt(self, symbol: str, data: dict) -> str:
        """第一轮: 各Agent给出独立初始判断"""
        current = data['current_price']
        ps = data['price_summary']
        seq = data.get('sequence', {})
        fac = data.get('factor', {})
        trans = data.get('transformer', {})
        news = data.get('news', [])
        
        news_text = '\n'.join(f'  - {h}' for h in news[:10]) if news else '  无新闻数据'
        news_full = data.get('news_full', '')
        if news_full:
            news_text = news_full
        
        # 预处理format值避免str类型报错
        rsi_val = fac.get('rsi', 50)
        rsi_str = f'{rsi_val:.0f}' if isinstance(rsi_val, (int, float)) else str(rsi_val)
        vol_val = fac.get('volatility', 0)
        vol_str = f'{vol_val:.1%}' if isinstance(vol_val, (int, float)) else str(vol_val)
        ratio_val = fac.get('vol_ratio', 1)
        ratio_str = f'{ratio_val:.1f}' if isinstance(ratio_val, (int, float)) else str(ratio_val)
        ma20p = fac.get('ma20_position', 0)
        ma20_str = f'{ma20p:+.1%}' if isinstance(ma20p, (int, float)) else str(ma20p)
        ma60p = fac.get('ma60_position', 0)
        ma60_str = f'{ma60p:+.1%}' if isinstance(ma60p, (int, float)) else str(ma60p)
        
        prompt = f"""你是股票分析多Agent系统，请扮演6个不同的分析Agent，各自独立分析{symbol}并给出判断。

当前价格: {current:.2f}
价格数据:
  1日: {ps['ret_1d']:+.2%}  5日: {ps['ret_5d']:+.2%}  20日: {ps['ret_20d']:+.2%}
  60日: {ps['ret_60d']:+.2%}  120日: {ps['ret_120d']:+.2%}  250日: {ps['ret_250d']:+.2%}
  MA5: {ps['ma5']:.2f}  MA20: {ps['ma20']:.2f}  MA60: {ps['ma60']:.2f}

技术指标:
  RSI(14): {rsi_str}  波动率: {vol_str}  量比: {ratio_str}x
  近20日涨跌比: {fac.get('up_days_20','?')}涨/{fac.get('down_days_20','?')}跌
  距MA20: {ma20_str}  距MA60: {ma60_str}

模型信号:
  时序塔: {seq.get('signal','?')} prob_up={seq.get('prob_up',0):.3f}
  Transformer: {trans.get('direction','?')} prob={trans.get('prob_up',0):.2f}

新闻:
{news_text}

=== 请以6个Agent身份给出独立判断 ===

要求：每个Agent写一份200字以上的分析研报，包含详细的数据分析、逻辑推理和明确结论。

返回JSON格式(只返回JSON，reasoning字段至少200字):
{{
  "agents": {{
    "短线时序员": {{
      "signal": "BUY/HOLD/SELL",
      "confidence": 0.xx,
      "target_price": xxx,
      "reasoning": "详细分析研报(至少200字，含数据+逻辑+结论)",
      "key_factors": ["利好1"],
      "risks": ["风险1"]
    }},
    "中线时序员": {{同上}},
    "长线时序员": {{同上}},
    "因子分析员": {{
      "signal": "...",
      "confidence": 0.xx,
      "reasoning": "基于RSI/波动率/量比的研报(至少200字)",
      "key_factors": [],
      "risks": []
    }},
    "Transformer分析员": {{
      "signal": "...",
      "confidence": 0.xx,
      "reasoning": "基于Transformer模型输出的研报(至少200字)",
      "key_factors": [],
      "risks": []
    }},
    "情绪分析员": {{
      "signal": "...",
      "confidence": 0.xx,
      "reasoning": "基于新闻情绪+市场氛围的研报(至少200字)",
      "key_factors": [],
      "risks": []
    }}
  }}
}}"""
        return prompt
    
    def _find_debate_pairs(self, opinions: dict) -> list:
        """找意见不同的Agent配对辩论"""
        pairs = []
        agents = list(opinions.keys())
        for i, a1 in enumerate(agents):
            for a2 in agents[i+1:]:
                s1 = opinions[a1].get('signal', 'HOLD')
                s2 = opinions[a2].get('signal', 'HOLD')
                if s1 != s2:
                    pairs.append((a1, a2))
        return pairs[:4]
    
    def _build_attack_prompt(self, symbol: str, attacker: str, defender: str,
                              opinions: dict, agent_data: dict) -> str:
        """构建Agent辩论发言prompt"""
        att_op = opinions[attacker]
        def_op = opinions[defender]
        current = agent_data['current_price']
        
        prompt = f"""你是{attacker}，你的观点是{att_op['signal']}(conf={att_op['confidence']:.2f})。
你认为{defender}的{def_op['signal']}判断有问题。

{defender}的理由: {def_op.get('reasoning','')[:200]}

{symbol}当前价格: {current:.2f}

请以{attacker}的身份进行辩论：用具体数据反驳{defender}，不说"我觉得"。

返回JSON: {{"signal":"BUY/HOLD/SELL","confidence":0.xx,"argument":"你的反驳论据(引用具体数据，100字)"}}"""
        return prompt
    
    def _build_round2_prompt(self, symbol: str, data: dict, 
                              round1_agents: dict, round1_response: str) -> str:
        """第二轮: Agent互相辩论"""
        current = data['current_price']
        ps = data['price_summary']
        
        # 第一轮摘要
        r1_summary = ""
        for name, op in round1_agents.items():
            r1_summary += f"  {name}: {op.get('signal','?')}(conf={op.get('confidence',0):.2f}) → {op.get('reasoning','')[:60]}\n"
        
        prompt = f"""你是股票分析多Agent辩论系统。第一轮各Agent已给出独立判断，现在进入辩论环节。

{symbol} 当前价: {current:.2f}

第一轮各Agent判断:
{r1_summary}

=== 辩论规则 ===

请让各Agent进行深度辩论:
1. 每个Agent必须至少回应2个其他Agent，尤其是意见不同的
2. 指出对方分析中的不足或忽视的因素
3. 引用具体的价格数据、技术指标来支撑自己的论点
4. 被有力论据说服的Agent应当改变立场并在changed字段标记true

辩论后每个Agent给出修正后的最终判断(100字以上)。

返回JSON(只返回JSON):
{{
  "debate": [
    {{"agent": "短线时序员", "response_to": "中线时序员", "argument": "我的分析反驳(至少50字)"}},
    {{"agent": "短线时序员", "response_to": "长线时序员", "argument": "..."}},
    {{"agent": "中线时序员", "response_to": "短线时序员", "argument": "..."}},
    {{"agent": "长线时序员", "response_to": "短线时序员", "argument": "..."}},
    {{"agent": "因子分析员", "response_to": "Transformer分析员", "argument": "..."}},
    {{"agent": "Transformer分析员", "response_to": "因子分析员", "argument": "..."}}
  ],
  "agents_final": {{
    "短线时序员": {{"signal": "BUY/HOLD/SELL", "confidence": 0.xx, "changed": true/false, "reasoning": "辩论后的最终判断(至少100字)"}},
    "中线时序员": {{同上}},
    "长线时序员": {{同上}},
    "因子分析员": {{同上}},
    "Transformer分析员": {{同上}},
    "情绪分析员": {{同上}}
  }}
}}"""
        return prompt
    
    def _build_final_prompt(self, symbol: str, data: dict,
                             round1: dict, round2: dict, 
                             r1_text: str, r2_text: str) -> str:
        """最终轮: 主席综合裁决"""
        current = data['current_price']
        ps = data['price_summary']
        
        # 第二轮最终投票
        r2_summary = ""
        signals = Counter()
        total_conf = 0
        for name, op in round2.items():
            sig = op.get('signal', 'HOLD')
            conf = op.get('confidence', 0.5)
            changed = op.get('changed', False)
            r2_summary += f"  {name}: {sig}(conf={conf:.2f}){' 🔄变更' if changed else ''}\n"
            signals[sig] += 1
            total_conf += conf
        
        vote_summary = f"BUY={signals['BUY']} HOLD={signals['HOLD']} SELL={signals['SELL']}"
        
        prompt = f"""你是股票量化分析主席，听完辩论后做出最终裁决。

{symbol} 当前价: {current:.2f}
20日均线: {ps['ma20']:.2f}  60日均线: {ps['ma60']:.2f}

辩论后各Agent最终投票:
{r2_summary}
投票统计: {vote_summary}

请综合所有Agent的辩论过程，给出你的最终判断。

返回JSON(只返回JSON):
{{
  "signal": "BUY/HOLD/SELL",
  "confidence": 0.xx,
  "target_price": xxx,
  "stop_loss": xxx,
  "reasoning": "主席综合判断理由(50字内)",
  "debate_summary": "辩论过程一句话总结"
}}"""
        return prompt
    
    def _parse_agent_opinions(self, response: str, previous: dict = None) -> dict:
        """解析LLM返回的Agent意见"""
        if previous is None:
            previous = {}
        
        result = {}
        data = _extract_json(response)
        
        # 尝试"agents"字段(第一轮)
        agents_data = data.get('agents', {})
        # 尝试"agents_final"字段(第二轮)
        if not agents_data:
            agents_data = data.get('agents_final', {})
        
        # 如果还没找到，尝试直接从文本中提取signal
        if not agents_data:
            import re
            agents_data = {}
            # 尝试匹配 "agent名": {"signal": "xxx",...}
            pattern = r'"(\w+)":\s*\{[^}]*"signal":\s*"(\w+)"[^}]*"confidence":\s*([\d.]+)'
            for m in re.finditer(pattern, response):
                name = m.group(1)
                sig = m.group(2)
                conf = float(m.group(3))
                agents_data[name] = {'signal': sig, 'confidence': conf, 'reasoning': '从文本提取'}
        
        if agents_data:
            for name, op in agents_data.items():
                result[name] = {
                    'signal': op.get('signal', 'HOLD').upper(),
                    'confidence': float(op.get('confidence', 0.5)),
                    'target_price': float(op.get('target_price', 0)),
                    'reasoning': op.get('reasoning', ''),
                    'key_factors': op.get('key_factors', []),
                    'risks': op.get('risks', []),
                    'changed': op.get('changed', False),
                }
        
        # 如果没有解析到结构化数据，保留上一轮结果
        if not result and previous:
            return previous
        
        # 确保6个Agent都在
        for name in ['短线时序员', '中线时序员', '长线时序员', 
                      '因子分析员', 'Transformer分析员', '情绪分析员']:
            if name not in result:
                result[name] = previous.get(name, {
                    'signal': 'HOLD', 'confidence': 0.5, 'reasoning': '未参与'
                })
        
        return result


# ============================================================
# 便捷预测函数
# ============================================================

def debate_predict(symbol: str, price_df: pd.DataFrame = None,
                   news_list: list = None, verbose: bool = True,
                   max_rounds: int = 2) -> dict:
    """
    多Agent辩论预测入口
    
    返回:
        dict with: signal, confidence, target_price, stop_loss,
                   reasoning, debate_process, agent_final_votes
    """
    from data_loader import DataLoader
    
    # 加载数据
    if price_df is None:
        loader = DataLoader(cache_dir='data')
        price_df = loader.load_price_data(symbol, days=360)
        if price_df is None or len(price_df) < 60:
            return {'signal': 'HOLD', 'confidence': 0.0, 'reasoning': '数据不足'}
    
    # 提取各Agent原始数据
    agent_data = extract_agent_data(symbol, price_df, news_list)
    
    # 发起辩论
    chair = DebateChair(max_rounds=max_rounds)
    t0 = time.time()
    result = chair.debate(symbol, agent_data, verbose=verbose)
    
    # 自动保存辩论日志
    try:
        from sqplogger import DebateLogger
        logger = DebateLogger()
        # 提取round1/round2
        debate_records = getattr(chair, '_last_round1', {})
        debate_round2 = getattr(chair, '_last_round2', {})
        logger.log_debate(
            symbol, agent_data,
            result.get('round1', {}),
            result.get('round2', {}),
            result, time.time() - t0
        )
    except Exception:
        pass
    
    return result


# ============================================================
# 命令行测试
# ============================================================

if __name__ == '__main__':
    import sys
    symbol = sys.argv[1] if len(sys.argv) > 1 else '600519.SH'
    
    print(f'🚀 多Agent辩论预测: {symbol}')
    
    from data_loader import DataLoader
    loader = DataLoader(cache_dir='data')
    df = loader.load_price_data(symbol, days=360)
    
    result = debate_predict(symbol, df, verbose=True)
    
    print(f'\n📊 辩论结果:')
    print(f'  信号: {result["signal"]}')
    print(f'  置信度: {result["confidence"]:.2f}')
    print(f'  目标价: {result["target_price"]:.2f}')
    print(f'  止损: {result["stop_loss"]:.2f}')
    print(f'  理由: {result["reasoning"]}')
    print(f'  辩论过程: {result.get("debate_process", "")}')
    print(f'  最终投票: {result["agent_final_votes"]}')
